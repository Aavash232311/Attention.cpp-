#pragma once
struct LinearParams // just binary pointer can be used for layer norm or anything that contains two parameter pairs
{
    float *Weight;
    float *Bias;
};