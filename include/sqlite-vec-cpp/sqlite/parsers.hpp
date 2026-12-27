#pragma once

#include <sqlite3.h>
#include <cctype>
#include <charconv>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <string>
#include <string_view>
#include <vector>
#include "../utils/error.hpp"
#include "../vector_view.hpp"
#include "functions.hpp"

namespace sqlite_vec_cpp::sqlite {

/// JSON whitespace detection (from sqlite-vec.c)
constexpr bool is_json_space(char c) noexcept {
    return c == ' ' || c == '\t' || c == '\n' || c == '\r';
}

/// Parse JSON array string to vector
/// Format: "[1.0, 2.5, 3.14, ...]"
template <typename T> Result<std::vector<T>> parse_json_array(std::string_view json_str) {
    std::vector<T> result;
    bool saw_closing_bracket = false;

    // Skip leading whitespace
    std::size_t i = 0;
    while (i < json_str.size() && is_json_space(json_str[i])) {
        ++i;
    }

    // Check if we have content
    if (i >= json_str.size()) {
        return err<std::vector<T>>(Error::invalid_argument("Empty JSON string"));
    }

    // Must start with '['
    if (json_str[i] != '[') {
        return err<std::vector<T>>(Error::invalid_argument("JSON array must start with '['"));
    }
    ++i;

    // Pre-allocate assuming reasonable size
    result.reserve(json_str.size() / 4);

    while (i < json_str.size()) {
        // Skip whitespace
        while (i < json_str.size() && is_json_space(json_str[i])) {
            ++i;
        }

        if (i >= json_str.size()) {
            return err<std::vector<T>>(Error::invalid_argument("Unexpected end of JSON array"));
        }

        // Check for end of array
        if (json_str[i] == ']') {
            ++i;
            saw_closing_bracket = true;
            break;
        }

        // Parse number
        T value{};
        const char* start = json_str.data() + i;
        const char* const json_end = json_str.data() + json_str.size();

        if constexpr (std::is_floating_point_v<T>) {
            // Bounded scan to the next JSON delimiter so we never read past json_str.size().
            std::size_t tok_end_idx = i;
            while (tok_end_idx < json_str.size() && !is_json_space(json_str[tok_end_idx]) &&
                   json_str[tok_end_idx] != ',' && json_str[tok_end_idx] != ']') {
                ++tok_end_idx;
            }

            std::string_view token = json_str.substr(i, tok_end_idx - i);
            if (token.empty()) {
                return err<std::vector<T>>(Error::invalid_argument(
                    "Failed to parse number in JSON array at position " + std::to_string(i)));
            }

            // Reject hex floats (0x/0X) and any non-JSON characters before parsing.
            for (char ch : token) {
                if (ch == 'x' || ch == 'X') {
                    return err<std::vector<T>>(Error::invalid_argument(
                        "Hexadecimal floats are not allowed in JSON array at position " +
                        std::to_string(i)));
                }
            }

            double parsed = 0.0;
            bool parse_ok = false;
#if defined(__cpp_lib_to_chars) && __cpp_lib_to_chars >= 201611L
            {
                auto [ptr, ec] = std::from_chars(token.data(), token.data() + token.size(), parsed,
                                                 std::chars_format::general);
                parse_ok = (ec == std::errc{} && ptr == token.data() + token.size());
            }
#else
            {
                char stack_buf[128];
                std::string heap_buf;
                const char* c_tok = nullptr;
                if (token.size() < sizeof(stack_buf)) {
                    std::memcpy(stack_buf, token.data(), token.size());
                    stack_buf[token.size()] = '\0';
                    c_tok = stack_buf;
                } else {
                    heap_buf.assign(token.data(), token.size());
                    c_tok = heap_buf.c_str();
                }
                char* endptr = nullptr;
                parsed = std::strtod(c_tok, &endptr);
                parse_ok = (endptr == c_tok + token.size());
            }
#endif

            if (!parse_ok || !std::isfinite(parsed)) {
                return err<std::vector<T>>(Error::invalid_argument(
                    "Failed to parse finite number in JSON array at position " +
                    std::to_string(i)));
            }

            value = static_cast<T>(parsed);
            if (!std::isfinite(value)) {
                return err<std::vector<T>>(Error::invalid_argument(
                    "Floating-point overflow in JSON array at position " + std::to_string(i)));
            }
            i = tok_end_idx;
        } else {
            // Use from_chars for integers (C++17)
            auto [ptr, ec] = std::from_chars(start, json_end, value);

            if (ec != std::errc{}) {
                return err<std::vector<T>>(Error::invalid_argument(
                    "Failed to parse integer in JSON array at position " + std::to_string(i)));
            }

            i += static_cast<std::size_t>(ptr - start);
        }

        result.push_back(value);

        // Skip whitespace after number
        while (i < json_str.size() && is_json_space(json_str[i])) {
            ++i;
        }

        // Check for comma or end
        if (i < json_str.size()) {
            if (json_str[i] == ',') {
                ++i;
            } else if (json_str[i] != ']') {
                return err<std::vector<T>>(Error::invalid_argument(
                    "Expected ',' or ']' in JSON array at position " + std::to_string(i)));
            }
        }
    }

    if (!saw_closing_bracket) {
        return err<std::vector<T>>(Error::invalid_argument("JSON array must end with ']'"));
    }

    while (i < json_str.size() && is_json_space(json_str[i])) {
        ++i;
    }

    if (i != json_str.size()) {
        return err<std::vector<T>>(
            Error::invalid_argument("Unexpected trailing characters after JSON array"));
    }

    if (result.empty()) {
        return err<std::vector<T>>(
            Error::invalid_argument("Zero-length vectors are not supported"));
    }

    return Result<std::vector<T>>(std::move(result));
}

/// Parse vector from SQLite value (BLOB or TEXT)
/// Handles both binary blobs and JSON arrays
template <typename T> Result<std::vector<T>> parse_vector_from_value(const Value& value) {
    if (value.is_null()) {
        return err<std::vector<T>>(Error::invalid_argument("Vector value is NULL"));
    }

    if (value.is_blob()) {
        // Binary format
        auto blob = value.as_blob();

        if (blob.empty()) {
            return err<std::vector<T>>(
                Error::invalid_argument("Zero-length vectors are not supported"));
        }

        if (blob.size() % sizeof(T) != 0) {
            return err<std::vector<T>>(Error::invalid_argument(
                "Invalid vector BLOB length. Must be divisible by " + std::to_string(sizeof(T)) +
                ", found " + std::to_string(blob.size())));
        }

        std::size_t num_elements = blob.size() / sizeof(T);
        std::vector<T> result(num_elements);
        std::memcpy(result.data(), blob.data(), blob.size());

        if constexpr (std::is_floating_point_v<T>) {
            for (const T v : result) {
                if (!std::isfinite(v)) {
                    return err<std::vector<T>>(Error::invalid_argument(
                        "Non-finite floating-point value (NaN/Inf) in vector BLOB"));
                }
            }
        }

        return Result<std::vector<T>>(std::move(result));
    } else if (value.is_text()) {
        // JSON format
        auto text = value.as_text();

        if (text.empty()) {
            return err<std::vector<T>>(
                Error::invalid_argument("Zero-length vectors are not supported"));
        }

        return parse_json_array<T>(text);
    }

    return err<std::vector<T>>(Error::invalid_argument("Vector value must be BLOB or TEXT type"));
}

/// Parse bitvector from value (for hamming distance)
inline Result<std::vector<std::uint8_t>>
parse_bitvector_from_value(const Value& value, std::size_t& out_bit_dimensions) {
    if (!value.is_blob()) {
        return err<std::vector<std::uint8_t>>(
            Error::invalid_argument("Bitvector value must be BLOB type"));
    }

    auto blob = value.as_blob();

    if (blob.empty()) {
        return err<std::vector<std::uint8_t>>(
            Error::invalid_argument("Zero-length bitvectors are not supported"));
    }

    out_bit_dimensions = blob.size() * CHAR_BIT;

    std::vector<std::uint8_t> result(blob.begin(), blob.end());
    return Result<std::vector<std::uint8_t>>(std::move(result));
}

/// Format vector as JSON array string
template <typename T> std::string format_vector_as_json(std::span<const T> vec) {
    if (vec.empty()) {
        return "[]";
    }

    std::string result = "[";

    for (std::size_t i = 0; i < vec.size(); ++i) {
        if (i > 0) {
            result += ", ";
        }

        if constexpr (std::is_floating_point_v<T>) {
            // Use reasonable precision for floats
            char buffer[32];
            std::snprintf(buffer, sizeof(buffer), "%.6g", static_cast<double>(vec[i]));
            result += buffer;
        } else {
            result += std::to_string(vec[i]);
        }
    }

    result += "]";
    return result;
}

} // namespace sqlite_vec_cpp::sqlite
