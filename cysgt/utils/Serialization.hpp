#ifndef CYSGT_SERIALIZATION
#define CYSGT_SERIALIZATION

#include <istream>
#include <ostream>
#include <string>
#include <cstdlib>

// libstdc++ writes non-finite doubles as "inf" / "-inf" / "nan", but its
// operator>>(double) cannot read those tokens back: num_get feeds the input
// through a character whitelist that contains no letters beyond the exponent
// markers. Split statistics legitimately hold infinities -- GradHessStats::
// getVariance() returns infinity for fewer than two observations, and that
// propagates into Split::lossVariance -- so every double in the state file is
// read through strtod, which does understand them.
namespace cysgt
{
    inline double readDouble(std::istream &is)
    {
        std::string tok;
        is >> tok;

        if (tok.empty())
        {
            is.setstate(std::ios::failbit);
            return 0.0;
        }

        const char *begin = tok.c_str();
        char *end = 0;
        double v = std::strtod(begin, &end);

        if (end == begin)
        {
            is.setstate(std::ios::failbit);
            return 0.0;
        }

        return v;
    }
}

#endif
