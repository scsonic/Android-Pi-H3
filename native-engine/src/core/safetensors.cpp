#include "pih3/safetensors.h"

#include <cctype>
#include <cstring>
#include <stdexcept>

namespace pih3 {
namespace {

Dtype parse_dtype(std::string_view s) {
    if (s == "F32") return Dtype::F32;
    if (s == "F16") return Dtype::F16;
    if (s == "BF16") return Dtype::BF16;
    if (s == "I8") return Dtype::I8;
    if (s == "U8") return Dtype::U8;
    if (s == "I32") return Dtype::I32;
    if (s == "I64") return Dtype::I64;
    if (s == "F64") return Dtype::F64;
    if (s == "F8_E4M3") return Dtype::F8_E4M3;
    return Dtype::Unknown;
}

// Minimal fast JSON reader tailored for safetensors headers (zero third-party dependency)
struct JsonCursor {
    const char* p = nullptr;
    const char* end = nullptr;

    void skip_ws() {
        while (p < end && (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n')) ++p;
    }

    bool consume(char c) {
        skip_ws();
        if (p < end && *p == c) {
            ++p;
            return true;
        }
        return false;
    }

    void expect(char c) {
        if (!consume(c)) {
            throw std::runtime_error(std::string("Safetensors JSON: expected '") + c + "'");
        }
    }

    std::string parse_string() {
        expect('"');
        std::string out;
        while (p < end && *p != '"') {
            if (*p == '\\' && p + 1 < end) {
                ++p;
                char esc = *p++;
                switch (esc) {
                    case '"': out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/': out.push_back('/'); break;
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    default: out.push_back(esc); break;
                }
            } else {
                out.push_back(*p++);
            }
        }
        expect('"');
        return out;
    }

    std::int64_t parse_int() {
        skip_ws();
        bool neg = false;
        if (p < end && *p == '-') {
            neg = true;
            ++p;
        }
        std::int64_t val = 0;
        while (p < end && std::isdigit(static_cast<unsigned char>(*p))) {
            val = val * 10 + (*p - '0');
            ++p;
        }
        return neg ? -val : val;
    }

    void skip_value() {
        skip_ws();
        if (p >= end) return;
        if (*p == '"') {
            (void)parse_string();
        } else if (*p == '{') {
            ++p;
            if (!consume('}')) {
                do {
                    (void)parse_string();
                    expect(':');
                    skip_value();
                } while (consume(','));
                expect('}');
            }
        } else if (*p == '[') {
            ++p;
            if (!consume(']')) {
                do {
                    skip_value();
                } while (consume(','));
                expect(']');
            }
        } else {
            while (p < end && *p != ',' && *p != '}' && *p != ']' && !std::isspace(static_cast<unsigned char>(*p))) {
                ++p;
            }
        }
    }
};

} // namespace

SafetensorsFile::SafetensorsFile(const std::string& path) : file_(path) {
    if (file_.size() < 8) {
        throw std::runtime_error("SafetensorsFile: file too small: " + path);
    }
    std::uint64_t header_len = 0;
    std::memcpy(&header_len, file_.data(), sizeof(header_len));
    if (header_len == 0 || 8 + header_len > file_.size()) {
        throw std::runtime_error("SafetensorsFile: invalid header length in " + path);
    }
    const std::size_t data_base = 8 + static_cast<std::size_t>(header_len);
    const char* hdr_begin = reinterpret_cast<const char*>(file_.data() + 8);
    JsonCursor cur{hdr_begin, hdr_begin + header_len};

    cur.expect('{');
    if (!cur.consume('}')) {
        do {
            std::string key = cur.parse_string();
            cur.expect(':');
            if (key == "__metadata__") {
                cur.expect('{');
                if (!cur.consume('}')) {
                    do {
                        std::string mk = cur.parse_string();
                        cur.expect(':');
                        std::string mv = cur.parse_string();
                        metadata_.emplace(std::move(mk), std::move(mv));
                    } while (cur.consume(','));
                    cur.expect('}');
                }
            } else {
                TensorView tv;
                std::size_t off0 = 0, off1 = 0;
                cur.expect('{');
                if (!cur.consume('}')) {
                    do {
                        std::string fk = cur.parse_string();
                        cur.expect(':');
                        if (fk == "dtype") {
                            tv.dtype = parse_dtype(cur.parse_string());
                        } else if (fk == "shape") {
                            cur.expect('[');
                            if (!cur.consume(']')) {
                                do {
                                    tv.shape.push_back(cur.parse_int());
                                } while (cur.consume(','));
                                cur.expect(']');
                            }
                        } else if (fk == "data_offsets") {
                            cur.expect('[');
                            off0 = static_cast<std::size_t>(cur.parse_int());
                            cur.expect(',');
                            off1 = static_cast<std::size_t>(cur.parse_int());
                            cur.expect(']');
                        } else {
                            cur.skip_value();
                        }
                    } while (cur.consume(','));
                    cur.expect('}');
                }
                if (data_base + off1 > file_.size() || off1 < off0) {
                    throw std::runtime_error("SafetensorsFile: tensor '" + key + "' out of bounds");
                }
                tv.file_offset = data_base + off0;
                tv.bytes = off1 - off0;
                tv.data = file_.data() + tv.file_offset;
                names_.push_back(key);
                tensors_.emplace(std::move(key), std::move(tv));
            }
        } while (cur.consume(','));
        cur.expect('}');
    }
}

bool SafetensorsFile::has(std::string_view name) const {
    return tensors_.find(std::string(name)) != tensors_.end();
}

const TensorView& SafetensorsFile::at(std::string_view name) const {
    auto it = tensors_.find(std::string(name));
    if (it == tensors_.end()) {
        throw std::out_of_range("SafetensorsFile: missing tensor '" + std::string(name) + "'");
    }
    return it->second;
}

TelaW4A8LayerView SafetensorsFile::inspect_w4a8_layer(std::string_view prefix) const {
    auto find_opt = [&](const std::string& full_prefix, const char* suffix) -> const TensorView* {
        std::string k = full_prefix + suffix;
        auto it = tensors_.find(k);
        return (it == tensors_.end()) ? nullptr : &it->second;
    };

    std::string pfx(prefix);
    if (!find_opt(pfx, ".q_weight")) {
        std::string alt = "model.diffusion_model." + pfx;
        if (find_opt(alt, ".q_weight")) {
            pfx = alt;
        }
    }

    TelaW4A8LayerView view;
    view.q_weight = find_opt(pfx, ".q_weight");
    view.w_scale = find_opt(pfx, ".w_scale");
    view.lora_up = find_opt(pfx, ".lora_up");
    view.lora_down = find_opt(pfx, ".lora_down");
    view.smooth_scale = find_opt(pfx, ".smooth_scale");
    view.bias = find_opt(pfx, ".bias");

    if (view.q_weight && view.q_weight->shape.size() == 2) {
        view.N = static_cast<int>(view.q_weight->shape[0]);
        view.K = static_cast<int>(view.q_weight->shape[1] * 2);
    }
    if (view.w_scale && view.w_scale->shape.size() == 2 && view.w_scale->shape[1] > 0 && view.K > 0) {
        view.group_size = view.K / static_cast<int>(view.w_scale->shape[1]);
    }
    if (view.lora_up && view.lora_up->shape.size() == 2) {
        view.rank = static_cast<int>(view.lora_up->shape[1]);
    }
    return view;
}

} // namespace pih3
