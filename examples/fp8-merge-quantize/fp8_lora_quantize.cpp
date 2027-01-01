// fp8_lora_quantize.cpp - streaming quantization worker for the fp8 + LoRA on-the-fly merge pipeline.
//
// The python driver (fp8_merge_quantize.py) streams an fp8 safetensors model merged with a PEFT
// LoRA adapter, tensor by tensor, over a pipe. This worker resolves the target ggml type for every
// tensor with the same code llama-quantize uses (the llama-ext.h quantization API), quantizes the
// merged tensors with the same kernels and imatrix handling, and returns the quantized bytes.
// The driver writes them into the output GGUF, so no fp16/q8 intermediate ever touches disk.
//
// Wire protocol (stdin/stdout):
//   init (text lines):
//     INIT
//     MODEL <arch> <n_layer> <n_embd> <n_ff> <n_head> <n_head_kv> <n_expert> <head_k> <head_v>
//     PARAMS ftype=<name> pure=<0|1> output_tensor_type=<name|-> token_embedding_type=<name|->
//            quantize_output_tensor=<0|1> max_buf_size=<bytes> nthread=<n>
//     IMATRIX <path>                      (optional, single line, path may contain spaces)
//     TT <pattern> <ggml_type>            (repeatable; --tensor-type / --tensor-type-file)
//     T <name> <imatrix_name> <src_type> <n_dims> <ne0> [ne1] [ne2]   (repeatable, output order)
//     END
//   init response (length-prefixed frames, text payload only):
//     OK <ftype_int> <n_tensors> <imatrix_entries> <imatrix_chunks> [imatrix_dataset]
//     T <idx> <name> <target_type> <nbytes> <row_bytes>   (repeatable, manifest order)
//     END
//     (or a single: ERR <message>)
//   quant job (frame): [u64 payload_len] "QUANT <idx> <src_dtype> <nbytes>\n" + <nbytes> raw bytes
//   quant response (frame): [u64 payload_len] "DONE <idx> <target_type> <nbytes>\n" + <nbytes> bytes
//     (or: [u64 payload_len] "ERR <message>\n")
//   "QUIT\n" frame (no payload) shuts the worker down.
//   The 64-bit length keeps stacked-expert tensors (several GiB of raw source bytes)
//   frameable; a 32-bit one overflows on the first ffn_*_exps of a large MoE model.
//
// <src_type>/<src_dtype> is the intermediate GGUF type the classic pipeline would have produced
// (convert_hf_to_gguf.py --outtype f16: F16 for 2D+ weights, F32 for norms and 1D tensors).
// <name> is the output (GGUF-side) tensor name; <imatrix_name> is the name the imatrix was computed
// with (differs from <name> only when --prune-layers renumbered the layer).

#include "llama-ext.h"
#include "imatrix-loader.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

// ---------------------------------------------------------------------------
// ftype name table, mirrors tools/quantize/quantize.cpp QUANT_OPTIONS
// ---------------------------------------------------------------------------

struct quant_option {
    const char * name;
    llama_ftype ftype;
};

static const quant_option QUANT_OPTIONS[] = {
    { "Q1_0",     LLAMA_FTYPE_MOSTLY_Q1_0     },
    { "Q2_0",     LLAMA_FTYPE_MOSTLY_Q2_0     },
    { "Q4_0",     LLAMA_FTYPE_MOSTLY_Q4_0     },
    { "Q4_1",     LLAMA_FTYPE_MOSTLY_Q4_1     },
    { "MXFP4_MOE",LLAMA_FTYPE_MOSTLY_MXFP4_MOE},
    { "Q5_0",     LLAMA_FTYPE_MOSTLY_Q5_0     },
    { "Q5_1",     LLAMA_FTYPE_MOSTLY_Q5_1     },
    { "IQ2_XXS",  LLAMA_FTYPE_MOSTLY_IQ2_XXS  },
    { "IQ2_XS",   LLAMA_FTYPE_MOSTLY_IQ2_XS   },
    { "IQ2_S",    LLAMA_FTYPE_MOSTLY_IQ2_S    },
    { "IQ2_M",    LLAMA_FTYPE_MOSTLY_IQ2_M    },
    { "IQ1_S",    LLAMA_FTYPE_MOSTLY_IQ1_S    },
    { "IQ1_M",    LLAMA_FTYPE_MOSTLY_IQ1_M    },
    { "TQ1_0",    LLAMA_FTYPE_MOSTLY_TQ1_0    },
    { "TQ2_0",    LLAMA_FTYPE_MOSTLY_TQ2_0    },
    { "PTQ1_0",   LLAMA_FTYPE_MOSTLY_PTQ1_0   },
    { "Q2_K",     LLAMA_FTYPE_MOSTLY_Q2_K     },
    { "Q2_K_S",   LLAMA_FTYPE_MOSTLY_Q2_K_S   },
    { "IQ3_XXS",  LLAMA_FTYPE_MOSTLY_IQ3_XXS  },
    { "IQ3_S",    LLAMA_FTYPE_MOSTLY_IQ3_S    },
    { "IQ3_M",    LLAMA_FTYPE_MOSTLY_IQ3_M    },
    { "Q3_K",     LLAMA_FTYPE_MOSTLY_Q3_K_M   },
    { "IQ3_XS",   LLAMA_FTYPE_MOSTLY_IQ3_XS   },
    { "Q3_K_S",   LLAMA_FTYPE_MOSTLY_Q3_K_S   },
    { "Q3_K_M",   LLAMA_FTYPE_MOSTLY_Q3_K_M   },
    { "Q3_K_L",   LLAMA_FTYPE_MOSTLY_Q3_K_L   },
    { "IQ4_NL",   LLAMA_FTYPE_MOSTLY_IQ4_NL   },
    { "IQ4_XS",   LLAMA_FTYPE_MOSTLY_IQ4_XS   },
    { "Q4_K",     LLAMA_FTYPE_MOSTLY_Q4_K_M   },
    { "Q4_K_S",   LLAMA_FTYPE_MOSTLY_Q4_K_S   },
    { "Q4_K_M",   LLAMA_FTYPE_MOSTLY_Q4_K_M   },
    { "Q5_K",     LLAMA_FTYPE_MOSTLY_Q5_K_M   },
    { "Q5_K_S",   LLAMA_FTYPE_MOSTLY_Q5_K_S   },
    { "Q5_K_M",   LLAMA_FTYPE_MOSTLY_Q5_K_M   },
    { "Q6_K",     LLAMA_FTYPE_MOSTLY_Q6_K     },
    { "Q8_0",     LLAMA_FTYPE_MOSTLY_Q8_0     },
    { "F16",      LLAMA_FTYPE_MOSTLY_F16      },
    { "BF16",     LLAMA_FTYPE_MOSTLY_BF16     },
    { "F32",      LLAMA_FTYPE_ALL_F32         },
    { "COPY",     LLAMA_FTYPE_ALL_F32         },
};

static bool striequals(const char * a, const char * b) {
    while (*a && *b) {
        if (std::tolower(*a) != std::tolower(*b)) {
            return false;
        }
        a++; b++;
    }
    return *a == *b;
}

static bool try_parse_ftype(const std::string & ftype_str_in, llama_ftype & ftype, std::string & ftype_str_out) {
    std::string ftype_str;
    for (const auto ch : ftype_str_in) {
        ftype_str.push_back(std::toupper(ch));
    }
    for (const auto & it : QUANT_OPTIONS) {
        if (striequals(it.name, ftype_str.c_str())) {
            ftype = it.ftype;
            ftype_str_out = it.name;
            return true;
        }
    }
    try {
        const int ftype_int = std::stoi(ftype_str);
        for (const auto & it : QUANT_OPTIONS) {
            if (it.ftype == ftype_int) {
                ftype = it.ftype;
                ftype_str_out = it.name;
                return true;
            }
        }
    } catch (...) {
    }
    return false;
}

static ggml_type parse_ggml_type(const char * arg) {
    for (int i = 0; i < GGML_TYPE_COUNT; ++i) {
        const auto * name = ggml_type_name((ggml_type) i);
        if (name && striequals(name, arg)) {
            return (ggml_type) i;
        }
    }
    return GGML_TYPE_COUNT;
}

// ---------------------------------------------------------------------------
// imatrix loading, value normalization mirrors tools/quantize/quantize.cpp load_imatrix()
// ---------------------------------------------------------------------------

static int load_imatrix_values(const std::string & imatrix_file,
        std::vector<std::string> & imatrix_datasets,
        std::unordered_map<std::string, std::vector<float>> & values_data) {
    common_imatrix loaded;
    if (!common_imatrix_load(imatrix_file, loaded)) {
        throw std::runtime_error("failed to load imatrix from '" + imatrix_file + "'");
    }
    if (!loaded.is_legacy && !loaded.has_metadata) {
        throw std::runtime_error("missing imatrix metadata in file " + imatrix_file);
    }

    for (const auto & [name, entry] : loaded.entries) {
        const int64_t ncounts = (int64_t) entry.counts.size();
        if (ncounts == 0) {
            continue;
        }
        const int64_t nsums = (int64_t) entry.sums.size();
        if (nsums == 0) {
            continue;
        }
        const int64_t ne0 = nsums / ncounts;

        auto & values = values_data[name];
        values.resize(nsums);

        if (!loaded.is_legacy) {
            for (int64_t j = 0; j < ncounts; ++j) {
                const float count = (float) entry.counts[j];
                if (count > 0.0f) {
                    for (int64_t i = 0; i < ne0; ++i) {
                        values[j*ne0 + i] = entry.sums[j*ne0 + i] / count;
                    }
                } else {
                    for (int64_t i = 0; i < ne0; ++i) {
                        values[j*ne0 + i] = 1;
                    }
                }
            }
        } else {
            const int64_t ncall = entry.counts[0];
            if (ncall > 0) {
                for (int64_t i = 0; i < nsums; ++i) {
                    values[i] = entry.sums[i] / ncall;
                }
            } else {
                for (int64_t i = 0; i < nsums; ++i) {
                    values[i] = entry.sums[i];
                }
            }
        }
    }

    imatrix_datasets = std::move(loaded.datasets);
    return loaded.chunk_count;
}

// ---------------------------------------------------------------------------
// quantization kernels: copies of the static helpers in src/llama-quant.cpp,
// so the emitted bytes are identical to llama-quantize for identical inputs
// ---------------------------------------------------------------------------

static void dequantize_to_f32(ggml_type type,
        const void * data,
        float * f32_output,
        std::vector<std::thread> & workers,
        const size_t nelements,
        const int nthread) {
    const ggml_type_traits * qtype = ggml_get_type_traits(type);
    if (ggml_is_quantized(type) || ggml_needs_scale(type)) {
        if (qtype->to_float == nullptr) {
            throw std::runtime_error(std::string("type ") + ggml_type_name(type) + " unsupported for integer quantization: no dequantization available");
        }
    } else if (type != GGML_TYPE_F16 && type != GGML_TYPE_BF16) {
        throw std::runtime_error("cannot dequantize/convert tensor type " + std::string(ggml_type_name(type)));
    }

    if (nthread < 2) {
        if (type == GGML_TYPE_F16) { ggml_fp16_to_fp32_row((const ggml_fp16_t *) data, f32_output, nelements); }
        else if (type == GGML_TYPE_BF16) { ggml_bf16_to_fp32_row((const ggml_bf16_t *) data, f32_output, nelements); }
        else if (ggml_is_quantized(type) || ggml_needs_scale(type)) { qtype->to_float(data, f32_output, nelements); }
        else { throw std::runtime_error("fatal error"); }
        return;
    }

    size_t block_size;
    if (type == GGML_TYPE_F16 || type == GGML_TYPE_BF16) { block_size = 1; }
    else { block_size = (size_t) ggml_blck_size(type); }

    const size_t block_size_bytes = ggml_type_size(type);

    const size_t nblocks = nelements / block_size;
    const size_t blocks_per_thread = nblocks / nthread;
    const size_t spare_blocks = nblocks - (blocks_per_thread * nthread);

    size_t in_buff_offs = 0;
    size_t out_buff_offs = 0;

    for (int tnum = 0; tnum < nthread; tnum++) {
        const size_t thr_blocks = blocks_per_thread + (tnum == nthread - 1 ? spare_blocks : 0);
        const size_t thr_elems = thr_blocks * block_size;
        const size_t thr_block_bytes = thr_blocks * block_size_bytes;

        auto compute = [qtype] (ggml_type typ, const uint8_t * inbuf, float * outbuf, int nels) {
            if (typ == GGML_TYPE_F16) { ggml_fp16_to_fp32_row((const ggml_fp16_t *) inbuf, outbuf, nels); }
            else if (typ == GGML_TYPE_BF16) { ggml_bf16_to_fp32_row((const ggml_bf16_t *) inbuf, outbuf, nels); }
            else { qtype->to_float(inbuf, outbuf, nels); }
        };
        workers.emplace_back(compute, type, (const uint8_t *) data + in_buff_offs, f32_output + out_buff_offs, thr_elems);
        in_buff_offs += thr_block_bytes;
        out_buff_offs += thr_elems;
    }
    for (auto & w : workers) { w.join(); }
    workers.clear();
}

static size_t quantize_rows(ggml_type new_type,
        const float * f32_data,
        void * new_data,
        const int64_t chunk_size,
        int64_t first_row,
        int64_t nrows,
        int64_t nrows_per_expert,
        int64_t n_per_row,
        const float * imatrix,
        std::vector<std::thread> & workers,
        const int nthread) {
    const size_t row_size = ggml_row_size(new_type, n_per_row);

    auto imatrix_for_row = [=](int64_t row_global) {
        return imatrix ? imatrix + (row_global / nrows_per_expert) * n_per_row : nullptr;
    };

    if (nthread < 2) {
        size_t new_size = 0;
        for (int64_t row = 0; row < nrows;) {
            const int64_t row_global = first_row + row;
            const int64_t this_nrow  = std::min(nrows - row, nrows_per_expert - row_global % nrows_per_expert);
            void * this_data = (char *) new_data + row * row_size;
            size_t this_size = ggml_quantize_chunk(new_type, f32_data + row * n_per_row, this_data, 0, this_nrow, n_per_row, imatrix_for_row(row_global));
            if (!ggml_validate_row_data(new_type, this_data, this_size)) { throw std::runtime_error("quantized data validation failed"); }

            new_size += this_size;
            row += this_nrow;
        }

        return new_size;
    }

    std::mutex mutex;
    int64_t counter = 0;
    size_t new_size = 0;
    bool valid = true;
    auto compute = [&mutex, &counter, &new_size, &valid, new_type, f32_data, new_data, chunk_size,
            first_row, nrows, nrows_per_expert, n_per_row, row_size, imatrix_for_row] {
        const int64_t nrows_per_chunk = chunk_size / n_per_row;
        size_t local_size = 0;
        while (true) {
            std::unique_lock<std::mutex> lock(mutex);
            if (counter >= nrows) {
                if (local_size > 0) { new_size += local_size; }
                break;
            }
            const int64_t row        = counter;
            const int64_t row_global = first_row + row;
            const int64_t this_nrow  = std::min(std::min(nrows - row, nrows_per_chunk), nrows_per_expert - row_global % nrows_per_expert);
            counter += this_nrow;
            lock.unlock();

            void * this_data = (char *) new_data + row * row_size;
            size_t this_size = ggml_quantize_chunk(new_type, f32_data + row * n_per_row, this_data, 0, this_nrow, n_per_row, imatrix_for_row(row_global));
            local_size += this_size;

            if (!ggml_validate_row_data(new_type, this_data, this_size)) {
                std::unique_lock<std::mutex> lock(mutex);
                valid = false;
                break;
            }
        }
    };

    for (int it = 0; it < nthread - 1; ++it) { workers.emplace_back(compute); }
    compute();
    for (auto & w : workers) { w.join(); }
    workers.clear();
    if (!valid) { throw std::runtime_error("quantized data validation failed"); }

    return new_size;
}

// mirrors src/llama-quant.cpp tensor_requires_imatrix()
static bool tensor_requires_imatrix(const char * tensor_name, const ggml_type dst_type, const llama_ftype ftype) {
    if (std::strcmp(tensor_name, "token_embd.weight") == 0 || std::strcmp(tensor_name, "per_layer_token_embd.weight") == 0 ||
        std::strcmp(tensor_name, "output.weight") == 0) { return false; }
    switch (dst_type) {
        case GGML_TYPE_IQ3_XXS:
        case GGML_TYPE_IQ2_XXS:
        case GGML_TYPE_IQ2_XS:
        case GGML_TYPE_IQ2_S:
        case GGML_TYPE_IQ1_M:
        case GGML_TYPE_IQ1_S:
            return true;
        case GGML_TYPE_Q2_K:
            return ftype == LLAMA_FTYPE_MOSTLY_Q2_K_S;
        default:
            return false;
    }
}

// ---------------------------------------------------------------------------
// wire I/O
// ---------------------------------------------------------------------------

// all stdin reads go through C stdio so that text lines and binary frames share one buffer
static bool read_line(std::string & line) {
    static char   * buf = nullptr;
    static size_t   len = 0;
    if (getdelim(&buf, &len, '\n', stdin) < 0) {
        return false;
    }
    line.assign(buf);
    while (!line.empty() && (line.back() == '\r' || line.back() == '\n')) {
        line.pop_back();
    }
    return true;
}

static std::vector<std::string> read_line_words(const std::string & line) {
    std::vector<std::string> words;
    std::string w;
    for (const char ch : line) {
        if (ch == ' ' || ch == '\t') {
            if (!w.empty()) { words.push_back(w); w.clear(); }
        } else {
            w.push_back(ch);
        }
    }
    if (!w.empty()) { words.push_back(w); }
    return words;
}

static bool read_u64(uint64_t & val) {
    return std::fread(&val, sizeof(val), 1, stdin) == 1;
}

static bool read_bytes(void * dst, size_t nbytes) {
    return nbytes == 0 || std::fread(dst, 1, nbytes, stdin) == nbytes;
}

static void write_frame(const std::string & header, const void * data, size_t nbytes) {
    const uint64_t payload_len = (uint64_t) (header.size() + nbytes);
    std::fwrite(&payload_len, sizeof(payload_len), 1, stdout);
    std::fwrite(header.data(), 1, header.size(), stdout);
    if (nbytes > 0) {
        std::fwrite(data, 1, nbytes, stdout);
    }
    std::fflush(stdout);
}

static void write_err_frame(const std::string & msg) {
    write_frame("ERR " + msg + "\n", nullptr, 0);
}

// ---------------------------------------------------------------------------
// worker state
// ---------------------------------------------------------------------------

struct tensor_job {
    std::string name;          // output GGUF name, used for type resolution
    std::string imatrix_name;  // imatrix lookup name (original layer numbering when pruned)
    ggml_type src_type = GGML_TYPE_COUNT;
    int n_dims = 0;
    int64_t ne[4] = {0, 0, 0, 0};
    ggml_type target_type = GGML_TYPE_COUNT;
    size_t nbytes = 0;
    size_t row_bytes = 0;
    int64_t nrows = 0;
};

struct worker {
    llama_ftype ftype = LLAMA_FTYPE_MOSTLY_Q8_0;
    int nthread = 0;
    size_t max_buf_size = 8ull*1024*1024*1024;
    std::unordered_map<std::string, std::vector<float>> values_data;
    std::vector<llama_model_imatrix_data> imatrix_arr;
    std::vector<std::pair<std::string, ggml_type>> tt_opts; // owns the strings tt_arr points into
    std::vector<llama_model_tensor_override> tt_arr;
    std::vector<tensor_job> jobs;
    std::vector<ggml_tensor *> stubs;

    // keep-alive for objects that outlive the function that created them
    llama_model * model = nullptr;
    quantize_state_impl * qs = nullptr;
    ggml_context * ctx = nullptr;

    std::vector<uint8_t> out_buf;
    std::vector<float> f32_buf;
    std::vector<uint8_t> work_buf;
    std::vector<std::thread> workers;
};

// ---------------------------------------------------------------------------
// init: parse the manifest, resolve target types, answer with the type plan
// ---------------------------------------------------------------------------

static void worker_init(worker & wk) {
    std::string line;
    if (!read_line(line) || line != "INIT") {
        throw std::runtime_error("expected INIT");
    }

    llama_quant_model_desc desc = {};
    llama_model_quantize_params params = llama_model_quantize_default_params();
    std::string arch_str; // desc.architecture points into it
    std::string imatrix_file;
    std::string ftype_str_in;
    bool have_model = false;
    bool have_ftype = false;

    for (;;) {
        if (!read_line(line)) {
            throw std::runtime_error("unexpected EOF in init manifest");
        }
        const auto words = read_line_words(line);
        if (words.empty()) {
            continue;
        }
        if (words[0] == "END") {
            break;
        } else if (words[0] == "MODEL" && words.size() == 10) {
            arch_str = words[1];
            desc.architecture  = arch_str.c_str();
            desc.n_layer       = (uint32_t) std::stoll(words[2]);
            desc.n_embd        = (uint32_t) std::stoll(words[3]);
            desc.n_ff          = (uint32_t) std::stoll(words[4]);
            desc.n_head        = (uint32_t) std::stoll(words[5]);
            desc.n_head_kv     = (uint32_t) std::stoll(words[6]);
            desc.n_expert      = (uint32_t) std::stoll(words[7]);
            desc.n_embd_head_k = (uint32_t) std::stoll(words[8]);
            desc.n_embd_head_v = (uint32_t) std::stoll(words[9]);
            have_model = true;
        } else if (words[0] == "PARAMS") {
            for (size_t i = 1; i < words.size(); ++i) {
                const std::string kv = words[i];
                const size_t eq = kv.find('=');
                if (eq == std::string::npos) {
                    throw std::runtime_error("malformed PARAMS entry: " + kv);
                }
                const std::string key = kv.substr(0, eq);
                const std::string val = kv.substr(eq + 1);
                if (key == "pure") {
                    params.pure = val == "1";
                } else if (key == "quantize_output_tensor") {
                    params.quantize_output_tensor = val == "1";
                } else if (key == "output_tensor_type" || key == "token_embedding_type") {
                    ggml_type * dst = key == "output_tensor_type" ? &params.output_tensor_type : &params.token_embedding_type;
                    if (val == "-") {
                        *dst = GGML_TYPE_COUNT;
                    } else {
                        *dst = parse_ggml_type(val.c_str());
                        if (*dst == GGML_TYPE_COUNT) {
                            throw std::runtime_error("invalid ggml_type '" + val + "' for " + key);
                        }
                    }
                } else if (key == "max_buf_size") {
                    wk.max_buf_size = (size_t) std::stoull(val);
                } else if (key == "nthread") {
                    wk.nthread = std::stoi(val);
                } else if (key == "ftype") {
                    ftype_str_in = val;
                    have_ftype = true;
                } else {
                    throw std::runtime_error("unknown PARAMS key: " + key);
                }
            }
        } else if (words[0] == "IMATRIX") {
            // the path is the remainder of the line, spaces included
            imatrix_file = line.substr(8);
            while (!imatrix_file.empty() && imatrix_file[0] == ' ') {
                imatrix_file.erase(imatrix_file.begin());
            }
        } else if (words[0] == "TT" && words.size() == 3) {
            const ggml_type type = parse_ggml_type(words[2].c_str());
            if (type == GGML_TYPE_COUNT) {
                throw std::runtime_error("invalid ggml_type '" + words[2] + "' for tensor-type pattern '" + words[1] + "'");
            }
            wk.tt_opts.emplace_back(words[1], type);
        } else if (words[0] == "T" && words.size() >= 5) {
            tensor_job job;
            job.name         = words[1];
            job.imatrix_name = words[2] == "-" ? job.name : words[2];
            job.src_type     = parse_ggml_type(words[3].c_str());
            job.n_dims       = std::stoi(words[4]);
            if (job.src_type == GGML_TYPE_COUNT || job.n_dims < 1 || job.n_dims > 4 || words.size() < (size_t) (5 + job.n_dims)) {
                throw std::runtime_error("malformed tensor entry: " + line);
            }
            for (int i = 0; i < job.n_dims; ++i) {
                job.ne[i] = std::stoll(words[5 + i]);
            }
            wk.jobs.push_back(std::move(job));
        } else {
            throw std::runtime_error("unknown init line: " + line);
        }
    }

    if (!have_model) {
        throw std::runtime_error("manifest has no MODEL line");
    }
    if (!have_ftype) {
        throw std::runtime_error("PARAMS line has no ftype=");
    }
    if (wk.jobs.empty()) {
        throw std::runtime_error("manifest has no tensors");
    }

    std::string ftype_str;
    if (!try_parse_ftype(ftype_str_in, wk.ftype, ftype_str)) {
        throw std::runtime_error("invalid ftype '" + ftype_str_in + "'");
    }
    params.ftype = wk.ftype;

    if (wk.nthread <= 0) {
        wk.nthread = (int) std::thread::hardware_concurrency();
    }
    params.nthread = wk.nthread;

    // imatrix
    int imatrix_chunks = 0;
    std::vector<std::string> imatrix_datasets;
    if (!imatrix_file.empty()) {
        imatrix_chunks = load_imatrix_values(imatrix_file, imatrix_datasets, wk.values_data);
        fprintf(stderr, "loaded %d imatrix entries from '%s' computed on %d chunks\n",
                (int) wk.values_data.size(), imatrix_file.c_str(), imatrix_chunks);
        for (const auto & kv : wk.values_data) {
            wk.imatrix_arr.push_back({kv.first.c_str(), kv.second.data(), kv.second.size()});
        }
        wk.imatrix_arr.push_back({nullptr, nullptr, 0});
        params.imatrix = wk.imatrix_arr.data();
    }

    // tensor-type overrides
    for (const auto & [pattern, type] : wk.tt_opts) {
        wk.tt_arr.push_back({pattern.c_str(), type});
    }
    wk.tt_arr.push_back({nullptr, GGML_TYPE_COUNT});
    params.tt_overrides = wk.tt_arr.data();

    // mock model + quantization state
    wk.model = llama_quant_model_from_metadata(&desc);
    wk.qs    = llama_quant_init(wk.model, &params);

    // stub ggml tensors (name + dims + intermediate type only, no data)
    struct ggml_init_params gctx_params = {
        /* .mem_size   */ (wk.jobs.size() + 2) * 4096,
        /* .mem_buffer */ nullptr,
        /* .no_alloc   */ true,
    };
    wk.ctx = ggml_init(gctx_params);
    for (auto & job : wk.jobs) {
        ggml_tensor * t = ggml_new_tensor(wk.ctx, job.src_type, job.n_dims, job.ne);
        ggml_set_name(t, job.name.c_str());
        wk.stubs.push_back(t);
    }

    // resolve target types with the same code llama-quantize uses
    std::vector<ggml_type> types(wk.jobs.size());
    llama_quant_compute_types(wk.qs, wk.ftype, wk.stubs.data(), types.data(), wk.jobs.size());

    for (size_t i = 0; i < wk.jobs.size(); ++i) {
        auto & job = wk.jobs[i];
        job.target_type = types[i];
        if (job.target_type != job.src_type && ggml_needs_scale(job.target_type)) {
            throw std::runtime_error("cannot quantize " + job.name + " to " + ggml_type_name(job.target_type) +
                ": this type needs a weight scale that this pipeline does not compute");
        }
        job.nrows     = ggml_nrows(wk.stubs[i]);
        job.row_bytes = ggml_row_size(job.target_type, job.ne[0]);
        job.nbytes    = (size_t) job.nrows * job.row_bytes;
    }

    // report the type plan
    std::string resp = "OK " + std::to_string((int) wk.ftype) + " " + std::to_string(wk.jobs.size()) + " " +
                       std::to_string(wk.values_data.size()) + " " + std::to_string(imatrix_chunks);
    if (!imatrix_datasets.empty()) {
        resp += " " + imatrix_datasets[0];
    }
    write_frame(resp + "\n", nullptr, 0);
    for (size_t i = 0; i < wk.jobs.size(); ++i) {
        const auto & job = wk.jobs[i];
        write_frame("T " + std::to_string(i) + " " + job.name + " " + ggml_type_name(job.target_type) + " " +
                    std::to_string(job.nbytes) + " " + std::to_string(job.row_bytes) + "\n", nullptr, 0);
    }
    write_frame("END\n", nullptr, 0);
}

// ---------------------------------------------------------------------------
// one quantization job
// ---------------------------------------------------------------------------

static void worker_quantize(worker & wk, int idx, ggml_type src_dtype, const uint8_t * src_data, size_t src_nbytes) {
    if (idx < 0 || idx >= (int) wk.jobs.size()) {
        throw std::runtime_error("tensor index out of range: " + std::to_string(idx));
    }
    auto & job = wk.jobs[idx];
    auto & t   = *wk.stubs[idx];

    const ggml_type new_type = job.target_type;

    if (new_type == job.src_type) {
        // copy path, same as llama-quantize when the target equals the current type
        if (src_nbytes != job.nbytes) {
            throw std::runtime_error(job.name + ": size mismatch, got " + std::to_string(src_nbytes) +
                " bytes, expected " + std::to_string(job.nbytes));
        }
        wk.out_buf.assign(src_data, src_data + src_nbytes);
        write_frame("DONE " + std::to_string(idx) + " " + ggml_type_name(new_type) + " " + std::to_string(src_nbytes) + "\n",
                    wk.out_buf.data(), src_nbytes);
        return;
    }

    if (src_dtype != job.src_type) {
        throw std::runtime_error(job.name + ": dtype mismatch, manifest says " + ggml_type_name(job.src_type) +
            ", got " + ggml_type_name(src_dtype));
    }

    // imatrix lookup, same rules as llama-quantize
    const float * imatrix = nullptr;
    if (!wk.values_data.empty()) {
        auto it = wk.values_data.find(job.imatrix_name);
        if (it == wk.values_data.end()) {
            fprintf(stderr, "====== did not find imatrix data for %s\n", job.name.c_str());
        } else {
            const int64_t imatrix_size = (int64_t) it->second.size();
            const int64_t expect = t.ne[0] * (t.ne[2] > 0 ? t.ne[2] : 1) * (t.ne[3] > 0 ? t.ne[3] : 1);
            if (imatrix_size == expect) {
                imatrix = it->second.data();
            } else {
                fprintf(stderr, "====== imatrix size %d is different from tensor size %d for %s\n",
                        (int) imatrix_size, (int) expect, job.name.c_str());
                const bool is_token_embd = std::strcmp(job.name.c_str(), "token_embd.weight") == 0 ||
                                           std::strcmp(job.name.c_str(), "per_layer_token_embd.weight") == 0;
                if (!is_token_embd) {
                    throw std::runtime_error("imatrix size " + std::to_string(imatrix_size) + " is different from tensor size " +
                        std::to_string(expect) + " for " + job.name);
                }
            }
        }
    }
    if (!imatrix && tensor_requires_imatrix(job.name.c_str(), new_type, wk.ftype)) {
        throw std::runtime_error("missing importance matrix for tensor " + job.name + " in a very low-bit quantization");
    }

    if (ggml_is_quantized(job.src_type)) {
        throw std::runtime_error(std::string("requantizing from type ") + ggml_type_name(job.src_type) + " is disabled");
    }

    const int64_t n_per_row        = t.ne[0];
    const int64_t nrows_per_expert = t.ne[1];
    const int64_t nrows_total      = job.nrows;

    const size_t row_size_src = ggml_row_size(job.src_type, n_per_row);
    const size_t row_size_dst = ggml_row_size(new_type,     n_per_row);

    // process the rows in slabs, so that the buffers stay below max_buf_size
    const size_t bytes_per_row = row_size_src + row_size_dst + (job.src_type == GGML_TYPE_F32 ? 0 : n_per_row*sizeof(float));
    const int64_t nrows_slab = std::max<int64_t>(1, std::min<int64_t>(nrows_total, (int64_t) (wk.max_buf_size / bytes_per_row)));

    static constexpr int64_t min_chunk_size = 32 * 512;
    const int64_t chunk_size = (n_per_row >= min_chunk_size ? n_per_row : n_per_row * ((min_chunk_size + n_per_row - 1)/n_per_row));

    wk.out_buf.clear();
    for (int64_t ir = 0; ir < nrows_total; ir += nrows_slab) {
        const int64_t nrows_cur     = std::min(nrows_slab, nrows_total - ir);
        const int64_t nelements_cur = nrows_cur * n_per_row;

        const uint8_t * src = src_data + (size_t) ir * row_size_src;

        const float * f32_data;
        if (job.src_type == GGML_TYPE_F32) {
            f32_data = (const float *) src;
        } else {
            if (wk.f32_buf.size() < (size_t) nelements_cur) {
                wk.f32_buf.resize(nelements_cur);
            }
            dequantize_to_f32(job.src_type, src, wk.f32_buf.data(), wk.workers, nelements_cur, wk.nthread);
            f32_data = wk.f32_buf.data();
        }

        if (wk.work_buf.size() < (size_t) nrows_cur * row_size_dst) {
            wk.work_buf.resize(nrows_cur * row_size_dst);
        }

        const int64_t nchunk = (nelements_cur + chunk_size - 1)/chunk_size;
        const int64_t nthread_use = wk.nthread > 1 ? std::max((int64_t) 1, std::min((int64_t) wk.nthread, nchunk)) : 1;

        const size_t size_cur = quantize_rows(new_type, f32_data, wk.work_buf.data(), chunk_size, ir, nrows_cur,
                nrows_per_expert, n_per_row, imatrix, wk.workers, nthread_use);

        wk.out_buf.insert(wk.out_buf.end(), wk.work_buf.begin(), wk.work_buf.begin() + size_cur);
    }

    write_frame("DONE " + std::to_string(idx) + " " + ggml_type_name(new_type) + " " + std::to_string(wk.out_buf.size()) + "\n",
                wk.out_buf.data(), wk.out_buf.size());
}

// ---------------------------------------------------------------------------
// main
// ---------------------------------------------------------------------------

static void usage(const char * exe) {
    printf("usage: %s [--help] [--version]\n", exe);
    printf("\nstreaming quantization worker for the fp8 + LoRA on-the-fly merge pipeline.\n");
    printf("worker mode (default): reads the manifest and quant jobs from stdin, writes results to stdout.\n");
    printf("type resolution (ftype, --tensor-type/--tensor-type-file patterns, --pure, --output-tensor-type,\n");
    printf("--token-embedding-type), imatrix handling and the quantization kernels mirror llama-quantize;\n");
    printf("see the protocol in the file header.\n");
}

int main(int argc, char ** argv) {
    setvbuf(stdout, nullptr, _IOFBF, 1 << 20);

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--help" || arg == "-h") {
            usage(argv[0]);
            return 0;
        }
        if (arg == "--version") {
            printf("%s (%s)\n", argv[0], llama_version());
            return 0;
        }
    }

    worker wk;
    try {
        worker_init(wk);

        // quant job loop
        for (;;) {
            uint64_t payload_len;
            if (!read_u64(payload_len)) {
                break; // EOF
            }
            if (payload_len > (uint64_t{1} << 40)) {
                throw std::runtime_error("quant frame too large");
            }
            std::vector<uint8_t> payload(payload_len);
            if (!read_bytes(payload.data(), payload_len)) {
                throw std::runtime_error("unexpected EOF in quant frame");
            }
            const std::string frame((const char *) payload.data(), payload_len);
            const size_t nl = frame.find('\n');
            if (nl == std::string::npos) {
                throw std::runtime_error("malformed quant frame");
            }
            const std::string hdr = frame.substr(0, nl);
            const uint8_t * data = payload.data() + nl + 1;
            const size_t data_len = payload_len - nl - 1;

            const auto words = read_line_words(hdr);
            if (words.empty()) {
                throw std::runtime_error("malformed quant frame header");
            }
            if (words[0] == "QUANT" && words.size() == 4) {
                const int idx = std::stoi(words[1]);
                const ggml_type src_dtype = parse_ggml_type(words[2].c_str());
                const size_t nbytes = (size_t) std::stoull(words[3]);
                if (src_dtype == GGML_TYPE_COUNT) {
                    throw std::runtime_error("invalid src dtype '" + words[2] + "'");
                }
                if (data_len != nbytes) {
                    throw std::runtime_error("QUANT frame payload size mismatch: header says " + words[3] +
                        ", got " + std::to_string(data_len));
                }
                try {
                    worker_quantize(wk, idx, src_dtype, data, nbytes);
                } catch (const std::exception & e) {
                    write_err_frame(e.what());
                    return 1;
                }
            } else if (words[0] == "QUIT") {
                break;
            } else {
                throw std::runtime_error("unknown frame: " + hdr);
            }
        }
    } catch (const std::exception & e) {
        write_err_frame(e.what());
        return 1;
    }

    return 0;
}