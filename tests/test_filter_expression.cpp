#include "../src/filter_expression.h"
#include <iostream>

int main() {
    struct Case { const wchar_t* value; const wchar_t* filter; bool expected; };
    const Case cases[] = {
        {L"75", L"50<x<100", true},
        {L"50", L"50<x<100", false},
        {L"100", L"50<x<100", false},
        {L"49.99", L"50<x<100", false},
        {L"100.01", L"50<x<100", false},
        {L"50", L"50<=x<=100", true},
        {L"100", L"50<=x<=100", true},
        {L"50", L"50<x<=100", false},
        {L"100", L"50<x<=100", true},
        {L"50", L"50<=x<100", true},
        {L"100", L"50<=x<100", false},
        {L"75", L"100 > x > 50", true},
        {L"50", L"100 >= X >= 50", true},
        {L"75", L"50 < х < 100", true},
        {L"100", L"50 ≤ Х ≤ 100", true},
        {L"-2,5", L" -3,5 < x <= -2,5 ", true},
        {L"0.002", L"1e-3<x<3e-3", true},
        {L"50", L">50", false},
        {L"51", L">50", true},
        {L"50", L">=50", true},
        {L"100", L"<=100", true},
        {L"100", L"<100", false},
        {L"51", L"x>50", true},
        {L"51", L"50<x", true},
        {L"50.0", L"50", true},
        {L"50", L"=50", true},
        {L"50", L"==50", true},
        {L"150", L"50", false},
        {L"50.5", L"50", false},
        {L"50", L"!=50", false},
        {L"51", L"!=50", true},
        {L"50", L"50..100", true},
        {L"100", L"100..50", true},
        {L"101", L"50..100", false},
        {L"EURUSD", L"eur", true},
        {L"EURUSD", L"gbp", false},
        {L"XAUUSD", L"xau", true},
        {L"", L"", true},
        {L"", L"50<x<100", false},
        {L"n/a", L">50", false},
        {L"75", L"50<x<", false},
        {L"75", L"50<<x<100", false},
        {L"75", L"50<x<100junk", false},
        {L"75", L"50<x<x<100", false},
        {L"75", L"50<100", false},
        {L"75", L"nan<x<100", false},
        {L"75", L"50<x<inf", false},
        {L"75", L"100<x<50", false},
        {L"75", L">", false},
        {L"75", L"50..100..200", false},
    };
    int failures = 0;
    for (const auto& c : cases) {
        if (result_filter::Matches(c.value, c.filter) != c.expected) {
            std::wcerr << L"Failed: " << c.value << L" filtered by " << c.filter << L'\n';
            ++failures;
        }
    }
    std::cout << std::size(cases) << " filter cases, " << failures << " failures\n";
    return failures ? 1 : 0;
}
