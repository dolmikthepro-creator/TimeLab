#pragma once

#include <algorithm>
#include <cmath>
#include <cwchar>
#include <cwctype>
#include <string>
#include <utility>
#include <vector>

namespace result_filter {

inline std::wstring Trim(const std::wstring& text) {
    const auto first = text.find_first_not_of(L" \t\r\n");
    if (first == std::wstring::npos) return {};
    return text.substr(first, text.find_last_not_of(L" \t\r\n") - first + 1);
}

inline bool Number(const std::wstring& text, double& value) {
    auto normalized = Trim(text);
    if (normalized.empty()) return false;
    std::replace(normalized.begin(), normalized.end(), L',', L'.');
    wchar_t* end = nullptr;
    value = std::wcstod(normalized.c_str(), &end);
    return end != normalized.c_str() && *end == L'\0' && std::isfinite(value);
}

inline bool Compare(double left, const std::wstring& op, double right) {
    if (op == L"<") return left < right;
    if (op == L">") return left > right;
    if (op == L"<=") return left <= right;
    if (op == L">=") return left >= right;
    if (op == L"=" || op == L"==") return std::fabs(left - right) < 1e-9;
    if (op == L"!=") return std::fabs(left - right) >= 1e-9;
    return false;
}

inline bool Matches(const std::wstring& value, const std::wstring& filter) {
    auto expr = Trim(filter);
    if (expr.empty()) return true;
    double cell = 0.0, target = 0.0;
    const bool numeric = Number(value, cell);
    // A bare number matches a numeric cell by equality, not by substring.
    if (Number(expr, target) && numeric) return Compare(cell, L"=", target);

    std::wstring normalized;
    for (wchar_t ch : expr) {
        if (ch == L'≤') normalized += L"<=";
        else if (ch == L'≥') normalized += L">=";
        else normalized += static_cast<wchar_t>(std::towlower(ch));
    }
    expr = std::move(normalized);
    const auto range = expr.find(L"..");
    if (range != std::wstring::npos) {
        double left = 0.0, right = 0.0;
        if (!numeric || !Number(expr.substr(0, range), left) || !Number(expr.substr(range + 2), right)) return false;
        if (left > right) std::swap(left, right);
        return cell >= left && cell <= right;
    }

    if (expr.find_first_of(L"<>=!") != std::wstring::npos) {
        if (!numeric) return false;
        // A leading comparison is shorthand for x followed by that comparison.
        if (expr.find_first_of(L"<>=!") == 0) expr = L"x" + expr;
        std::vector<double> operands;
        std::vector<std::wstring> ops;
        size_t start = 0;
        int variables = 0;
        for (;;) {
            const auto pos = expr.find_first_of(L"<>=!", start);
            const auto operand = Trim(expr.substr(start, pos == std::wstring::npos ? pos : pos - start));
            double number = 0.0;
            if (operand == L"x" || operand == L"х" || operand == L"Х") { number = cell; ++variables; }
            else if (!Number(operand, number)) return false;
            operands.push_back(number);
            if (pos == std::wstring::npos) break;
            size_t end = pos + 1;
            if (end < expr.size() && expr[end] == L'=') ++end;
            const auto op = expr.substr(pos, end - pos);
            if (op != L"<" && op != L">" && op != L"<=" && op != L">=" &&
                op != L"=" && op != L"==" && op != L"!=") return false;
            ops.push_back(op);
            if (ops.size() > 2) return false;
            start = end;
        }
        if (variables != 1 || operands.size() != ops.size() + 1) return false;
        for (size_t i = 0; i < ops.size(); ++i)
            if (!Compare(operands[i], ops[i], operands[i + 1])) return false;
        return true;
    }

    auto lower = value;
    std::transform(lower.begin(), lower.end(), lower.begin(), [](wchar_t ch) { return static_cast<wchar_t>(std::towlower(ch)); });
    return lower.find(expr) != std::wstring::npos;
}

}  // namespace result_filter
