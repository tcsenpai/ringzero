// T185: XCC's pow() returns nan for a zero or negative base, even with an integral exponent ((-2)^3 must be -8.0)
#pragma once
#include_next <math.h>
double rz_pow(double x, double y);
#define pow rz_pow
