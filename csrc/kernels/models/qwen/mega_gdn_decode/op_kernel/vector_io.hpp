#pragma once
#include "kernel_operator.h"

namespace mega {
using namespace AscendC;
template <class T>
__aicore__ inline LocalTensor<T> local(uint32_t byteOffset, uint32_t count)
{
    return LocalTensor<T>(TPosition::VECCALC, byteOffset, count);
}
template <class T>
__aicore__ inline GlobalTensor<T> global(GM_ADDR base)
{
    GlobalTensor<T> t;
    t.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(base));
    return t;
}
template <class T>
__aicore__ inline void load(LocalTensor<T> dst, GlobalTensor<T> src, int n)
{
    DataCopyExtParams p{1, static_cast<uint32_t>(n * sizeof(T)), 0, 0, 0};
    DataCopyPad(dst, src, p, DataCopyPadExtParams<T>{false, 0, 0, 0});
}
template <class T>
__aicore__ inline void store(GlobalTensor<T> dst, LocalTensor<T> src, int n)
{
    DataCopyExtParams p{1, static_cast<uint32_t>(n * sizeof(T)), 0, 0, 0};
    DataCopyPad(dst, src, p);
}
__aicore__ inline int smaller(int a, int b)
{
    return a < b ? a : b;
}
__aicore__ inline void sync()
{
    PipeBarrier<PIPE_ALL>();
}
template <class T>
__aicore__ inline void readRows(LocalTensor<T> dst, GlobalTensor<T> src, int rows, int width, int pitch)
{
    DataCopyExtParams copy{static_cast<uint16_t>(rows), static_cast<uint32_t>(width * sizeof(T)),
                           static_cast<uint32_t>((pitch - width) * sizeof(T)), 0, 0};
    DataCopyPad(dst, src, copy, DataCopyPadExtParams<T>{false, 0, 0, 0});
    sync();
}
template <class T>
__aicore__ inline void writeRows(GlobalTensor<T> dst, LocalTensor<T> src, int rows, int width, int pitch)
{
    DataCopyExtParams copy{static_cast<uint16_t>(rows), static_cast<uint32_t>(width * sizeof(T)), 0,
                           static_cast<uint32_t>((pitch - width) * sizeof(T)), 0};
    DataCopyPad(dst, src, copy);
    sync();
}
}  // namespace mega
