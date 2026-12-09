#ifndef PAPER_SHUFFLE_COMPAT_H
#define PAPER_SHUFFLE_COMPAT_H
#include <cstddef>
#define __shfl(value, lane) __shfl_sync(0xffffffffu, value, lane)
#endif
