# Stage 1 误杀审计（判读版）

判读口径：**这份文档应该被淘汰吗？**

- `ok` —— 淘汰正确（确实是垃圾 / 重复 / 含密钥 / 无有效代码）
- `fp` —— **误杀**（这份代码其实是有价值的训练数据）

填写方式：把每条下面的 `- 判定:` 改成 `- 判定: ok` 或 `- 判定: fp`（可选 `- 备注:`）。
全部填完后运行：

```bash
python -m src.scale.audit apply-verdicts <本文件> <对应的 .jsonl>
python -m src.scale.audit aggregate <对应的 .jsonl>
```

---

## A001 · cpp · R1 · vendor_path

- doc_id: `cpp_00000_002160`
- repo_path: `NeuKaDiS/KaDiS/external/RBC/external/tlx/tlx/string/compare_icase.cpp`
- 触发详情: `repo_path=NeuKaDiS/KaDiS/external/RBC/external/tlx/tlx/string/compare_icase.cpp`

```cpp
/*******************************************************************************
 * tlx/string/compare_icase.cpp
 *
 * Part of tlx - http://panthema.net/tlx
 *
 * Copyright (C) 2007-2017 <NAME> <<EMAIL>>
 *
 * All rights reserved. Published under the Boost Software License, Version 1.0
 ******************************************************************************/

#include <tlx/string/compare_icase.hpp>
#include <tlx/string/to_lower.hpp>

#include <algorithm>

namespace tlx {

int compare_icase(const char* a, const char* b) {

    while (*a != 0 && *b != 0)
    {
        int ca = to_lower(*a++);
        int cb = to_lower(*b++);

        if (ca == cb) continue;
        if (ca < cb) return -1;
        else return +1;
    }

    if (*a == 0 && *b != 0) return +1;
    else if (*a != 0 && *b == 0) return -1;
    else return 0;
}

int compare_icase(const char* a, const std::string& b) {

    std::string::const_iterator bi = b.begin();

    while (*a != 0 && bi != b.end())
    {
        int ca = to_lower(*a++);
        int cb = to_lower(*bi++);

        if (ca == cb) continue;
        if (ca < cb) return -1;
        else return +1;
    }

    if (*a == 0 && bi != b.end()) return +1;
    else if (*a != 0 && bi == b.end()) return -1;
    else return 0;
}

int compare_icase(const std::string& a, const char* b) {
    std::string::const_iterator ai = a.begin();

    while (ai != a.end() && *b != 0)
    {
        int ca = to_lower(*ai++);
        int cb = to_lower(*b++);
... (仅显示前 60 行)
```

- 判定: ok
- 备注: 第三方 vendored 库(tlx)，符合 vendor 去重口径

---

## A002 · cpp · R5 · dup_5gram_ratio

- doc_id: `cpp_00000_006183`
- repo_path: `src/graphics/tests/goldfish_test/goldfish_test.cc`
- 触发详情: `dup_ratio=0.377`

```cpp
// Copyright 2019 The Fuchsia Authors. All rights reserved.
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE file.

#include <fcntl.h>
#include <fuchsia/hardware/goldfish/llcpp/fidl.h>
#include <fuchsia/sysmem/llcpp/fidl.h>
#include <lib/fdio/directory.h>
#include <lib/fdio/fdio.h>
#include <lib/zx/channel.h>
#include <lib/zx/time.h>
#include <lib/zx/vmar.h>
#include <lib/zx/vmo.h>
#include <unistd.h>
#include <zircon/syscalls.h>
#include <zircon/types.h>

#include <gtest/gtest.h>

TEST(GoldfishPipeTests, GoldfishPipeTest) {
  int fd = open("/dev/class/goldfish-pipe/000", O_RDWR);
  EXPECT_GE(fd, 0);

  zx::channel channel;
  EXPECT_EQ(fdio_get_service_handle(fd, channel.reset_and_get_address()), ZX_OK);

  zx::channel pipe_client;
  zx::channel pipe_server;
  EXPECT_EQ(zx::channel::create(0, &pipe_client, &pipe_server), ZX_OK);

  llcpp::fuchsia::hardware::goldfish::PipeDevice::SyncClient pipe_device(std::move(channel));
  EXPECT_TRUE(pipe_device.OpenPipe(std::move(pipe_server)).ok());

  llcpp::fuchsia::hardware::goldfish::Pipe::SyncClient pipe(std::move(pipe_client));
  const size_t kSize = 3 * 4096;
  {
    auto result = pipe.SetBufferSize(kSize);
    ASSERT_TRUE(result.ok());
    EXPECT_EQ(result.Unwrap()->res, ZX_OK);
  }

  zx::vmo vmo;
  {
    auto result = pipe.GetBuffer();
    ASSERT_TRUE(result.ok());
    vmo = std::move(result.Unwrap()->vmo);
  }

  // Connect to pingpong service.
  constexpr char kPipeName[] = "pipe:pingpong";
  size_t bytes = strlen(kPipeName) + 1;
  EXPECT_EQ(vmo.write(kPipeName, 0, bytes), ZX_OK);

  {
    auto result = pipe.Write(bytes, 0);
    ASSERT_TRUE(result.ok());
    EXPECT_EQ(result.Unwrap()->res, ZX_OK);
    EXPECT_EQ(result.Unwrap()->actual, bytes);
  }

... (仅显示前 60 行)
```

- 判定: fp
- 备注: 真实 Fuchsia pipe 测试，重复来自断言模板，可用

---

## A003 · cpp · R2 · cpp_macro_only

- doc_id: `cpp_00000_008437`
- repo_path: `lib/log/log.hpp`
- 触发详情: ``

```cpp
#ifndef __LOG_HPP__
#define __LOG_HPP__

#define LOG0( format ) Serial.printf( "(%ld) " format, millis())
#define LOG1( format, x) Serial.printf( "(%ld) " format, millis(), x )

#endif
```

- 判定: ok
- 备注: 仅两条 Serial 日志宏，无实质逻辑

---

## A004 · cpp · R2 · cpp_macro_only

- doc_id: `cpp_00000_003350`
- repo_path: `src/Providers/UNIXProviders/PackageInConnector/UNIX_PackageInConnector_SOLARIS.hxx`
- 触发详情: ``

```cpp
#ifdef PEGASUS_OS_SOLARIS


#ifndef __UNIX_PACKAGEINCONNECTOR_PRIVATE_H
#define __UNIX_PACKAGEINCONNECTOR_PRIVATE_H


#endif


#endif
```

- 判定: ok
- 备注: 只剩 #ifdef 空壳，无任何内容

---

## A005 · cpp · R1 · vendor_path

- doc_id: `cpp_00000_000465`
- repo_path: `External/FEXCore/Source/Interface/Core/ArchHelpers/Arm64Emitter.cpp`
- 触发详情: `repo_path=External/FEXCore/Source/Interface/Core/ArchHelpers/Arm64Emitter.cpp`

```cpp
#include "Interface/Core/ArchHelpers/Arm64Emitter.h"

#include <FEXCore/Utils/LogManager.h>
#include <FEXCore/Core/CoreState.h>

#include "aarch64/cpu-aarch64.h"
#include "cpu-features.h"
#include "aarch64/instructions-aarch64.h"
#include "utils-vixl.h"

#include <tuple>

namespace FEXCore::CPU {
#define STATE x28

// We want vixl to not allocate a default buffer. Jit and dispatcher will manually create one.
Arm64Emitter::Arm64Emitter(size_t size) : vixl::aarch64::Assembler(size, vixl::aarch64::PositionDependentCode) {
  CPU.SetUp();

  auto Features = vixl::CPUFeatures::InferFromOS();
  SupportsAtomics = Features.Has(vixl::CPUFeatures::Feature::kAtomics);
  // RCPC is bugged on Snapdragon 865
  // Causes glibc cond16 test to immediately throw assert
  // __pthread_mutex_cond_lock: Assertion `mutex->__data.__owner == 0'
  SupportsRCPC = false; //Features.Has(vixl::CPUFeatures::Feature::kRCpc);

  if (SupportsAtomics) {
    // Hypervisor can hide this on the c630?
    Features.Combine(vixl::CPUFeatures::Feature::kLORegions);
  }

  SetCPUFeatures(Features);

  if (!SupportsAtomics) {
    WARN_ONCE("Host CPU doesn't support atomics. Expect bad performance");
  }

#ifdef _M_ARM_64
  // We need to get the CPU's cache line size
  // We expect sane targets that have correct cacheline sizes across clusters
  uint64_t CTR;
  __asm volatile ("mrs %[ctr], ctr_el0"
    : [ctr] "=r"(CTR));

  DCacheLineSize = 4 << ((CTR >> 16) & 0xF);
  ICacheLineSize = 4 << (CTR & 0xF);
#endif
}

void Arm64Emitter::LoadConstant(vixl::aarch64::Register Reg, uint64_t Constant) {
  bool Is64Bit = Reg.IsX();
  int Segments = Is64Bit ? 4 : 2;

  if (Is64Bit && ((~Constant)>> 16) == 0) {
    movn(Reg, (~Constant) & 0xFFFF);
    return;
  }

  movz(Reg, (Constant) & 0xFFFF, 0);
  for (int i = 1; i < Segments; ++i) {
... (仅显示前 60 行)
```

- 判定: ok
- 备注: External/FEXCore 第三方源码，vendor 去重合理

---

## A006 · cpp · R2 · cpp_copyright_only

- doc_id: `cpp_00000_001659`
- repo_path: `psx/_dump_/51/_dump_c_src_/diabpsx/source/preinv.cpp`
- 触发详情: `comment_ratio=0.64`

```cpp
// C:\diabpsx\SOURCE\PREINV.CPP

#include "types.h"

// address: 0x8014EE74
// line start: 103
// line end:   109
void InitInv__Fv() {
}


```

- 判定: ok
- 备注: 空函数桩 + dump 注释，无实现

---

## A007 · cpp · R5 · dup_5gram_ratio

- doc_id: `cpp_00000_010204`
- repo_path: `selfdrive/can/dbc_out/gm_global_a_object.cc`
- 触发详情: `dup_ratio=0.518`

```cpp
#include <cstdint>

#include "common.h"

namespace {

const Signal sigs_161[] = {
    {
      .name = "TimeStatus",
      .b1 = 0,
      .b2 = 28,
      .bo = 36,
      .is_signed = false,
      .factor = 1,
      .offset = 0,
      .is_little_endian = false,
      .type = SignalType::DEFAULT,
    },
    {
      .name = "RollingCounter",
      .b1 = 28,
      .b2 = 2,
      .bo = 34,
      .is_signed = false,
      .factor = 1,
      .offset = 0,
      .is_little_endian = false,
      .type = SignalType::DEFAULT,
    },
};
const Signal sigs_309[] = {
    {
      .name = "CtLghtDet",
      .b1 = 7,
      .b2 = 1,
      .bo = 56,
      .is_signed = false,
      .factor = 1,
      .offset = 0,
      .is_little_endian = false,
      .type = SignalType::DEFAULT,
    },
    {
      .name = "HiBmRecmnd",
      .b1 = 6,
      .b2 = 1,
      .bo = 57,
      .is_signed = false,
      .factor = 1,
      .offset = 0,
      .is_little_endian = false,
      .type = SignalType::DEFAULT,
    },
};
const Signal sigs_774[] = {
    {
      .name = "RollingCounter",
      .b1 = 0,
      .b2 = 2,
      .bo = 62,
... (仅显示前 60 行)
```

- 判定: ok
- 备注: DBC 生成的信号表，模板高度重复，信息密度低

---

## A008 · cpp · R4 · tree_sitter_error_ratio

- doc_id: `cpp_00000_003817`
- repo_path: `Systems/Engine/Area.hpp`
- 触发详情: `node_ratio=0.0056 byte_ratio=0.1192`

```cpp
///////////////////////////////////////////////////////////////////////////////
///
/// \file Area.hpp
/// 
///
/// Authors: <NAME>, <NAME>
/// Copyright 2010-2012, DigiPen Institute of Technology
///
///////////////////////////////////////////////////////////////////////////////
#pragma once

namespace Zero
{

class Area;

namespace Events
{
DeclareEvent(AreaChanged);
}

/// Sent when an area component's size or origin changes.
class AreaEvent : public Event
{
public:
  ZilchDeclareType(AreaEvent, TypeCopyMode::ReferenceType);

  /// The area component that triggered this event.
  Area* mArea;
};

class Area : public Component
{
public:
  ZilchDeclareType(Area, TypeCopyMode::ReferenceType);
  
  //Component Interface
  void Serialize(Serializer& stream) override;
  void Initialize(CogInitializer& initializer) override;
  void SetDefaults() override;
  void DebugDraw() override;

  /// Location of the Origin of the Area
  Location::Enum GetOrigin();
  void SetOrigin(Location::Enum type);

  /// Size of the Area
  Vec2 GetSize();
  void SetSize(Vec2 newSize);

  /// Local space Aabb for the area
  Aabb GetLocalAabb();
  /// World space Aabb for the area
  Aabb GetAabb();

  /// Offset of the given location in local space
  Vec2 LocalOffsetOf(Location::Enum location);
  Vec2 OffsetOfOffset(Location::Enum location);

  // Interanls
... (仅显示前 60 行)
```

- 判定: fp
- 备注: 引擎组件头文件，node_ratio 仅 0.0056，属解析噪声

---

## A009 · cpp · R1 · generated_marker

- doc_id: `cpp_00000_001304`
- repo_path: `src/cpotrf_mgpu.cpp`
- 触发详情: `marker='@generated'`

```cpp
/*
    -- MAGMA (version 1.6.1) --
       Univ. of Tennessee, Knoxville
       Univ. of California, Berkeley
       Univ. of Colorado, Denver
       @date January 2015

       @generated from zpotrf_mgpu.cpp normal z -> c, Fri Jan 30 19:00:13 2015

*/
#include "common_magma.h"


/**
    Purpose
    -------
    CPOTRF computes the Cholesky factorization of a complex Hermitian
    positive definite matrix dA.

    The factorization has the form
       dA = U**H * U,   if UPLO = MagmaUpper, or
       dA = L  * L**H,  if UPLO = MagmaLower,
    where U is an upper triangular matrix and L is lower triangular.

    This is the block version of the algorithm, calling Level 3 BLAS.

    Arguments
    ---------
    @param[in]
    ngpu    INTEGER
            Number of GPUs to use. ngpu > 0.

    @param[in]
    uplo    magma_uplo_t
      -     = MagmaUpper:  Upper triangle of dA is stored;
      -     = MagmaLower:  Lower triangle of dA is stored.

    @param[in]
    n       INTEGER
            The order of the matrix dA.  N >= 0.

    @param[in,out]
    d_lA    COMPLEX array of pointers on the GPU, dimension (ngpu)
            On entry, the Hermitian matrix dA distributed over GPUs
            (d_lA[d] points to the local matrix on the d-th GPU).
            It is distributed in 1D block column or row cyclic (with the
            block size of nb) if UPLO = MagmaUpper or MagmaLower, respectively.
            If UPLO = MagmaUpper, the leading N-by-N upper triangular
            part of dA contains the upper triangular part of the matrix dA,
            and the strictly lower triangular part of dA is not referenced.
            If UPLO = MagmaLower, the leading N-by-N lower triangular part
            of dA contains the lower triangular part of the matrix dA, and
            the strictly upper triangular part of dA is not referenced.
    \n
            On exit, if INFO = 0, the factor U or L from the Cholesky
            factorization dA = U**H * U or dA = L * L**H.

    @param[in]
    ldda     INTEGER
            The leading dimension of the array d_lA. LDDA >= max(1,N).
... (仅显示前 60 行)
```

- 判定: ok
- 备注: @generated 的 MAGMA 生成文件

---

## A010 · cpp · R3 · base64_heavy

- doc_id: `cpp_00000_001707`
- repo_path: `libCloudundancy/UtilityComponents/FunctionCallers/Member/VoidOneArgMemberFunctionCaller.cpp`
- 触发详情: `base64=0.737`

```cpp
#include "pch.h"
#include "libCloudundancy/UtilityComponents/FunctionCallers/Member/VoidOneArgMemberFunctionCaller.h"
```

- 判定: ok
- 备注: 仅两行 include，无实现

---

## A011 · cpp · R3 · size_too_small

- doc_id: `cpp_00000_002839`
- repo_path: `00_helloworld/cpp/hello.cpp`
- 触发详情: `size=81`

```cpp
// A sample program

#include <stdio.h>

int main(){
	printf("Hello World\n");
}
```

- 判定: ok
- 备注: Hello World 示例，训练价值极低

---

## A012 · cpp · R2 · alpha_frac

- doc_id: `cpp_00000_002312`
- repo_path: `510A.cpp`
- 触发详情: `alpha=0.245`

```cpp
#include<bits/stdc++.h>

using namespace std;

   /*
   NAME : <NAME>
   JUST CSE 2019 - 2020
   PROBLEM CODE : 510A
   LINK : https://codeforces.com/problemset/problem/510/A
   */

int main()
{
    int m, n, i = 0, j = 0, k = 2;
    cin >> m >> n;
    for(i = 0; i < m; i++){
        if(i % 2 == 0)
            for(j = 0; j < n; j++)
                cout << '#';
        else if(i % 2 == 1 && k % 2 == 0){
            for(j = 0; j < n; j++)
                if(j == n - 1)
                    cout << '#';
                else
                    cout << '.';
                k++;
        }
        else if(i % 2 == 1 && k % 2 == 1)
            {
                k--;
                for(j = 0; j < n; j++)
                    if(j == 0)
                        cout << '#';
                    else
                        cout << '.';
            }
    cout << endl;
    }
    return 0;
}
```

- 判定: fp
- 备注: Codeforces 题解，注释拉低字母占比，代码本身有效

---

## A013 · cpp · R2 · avg_line_len

- doc_id: `cpp_00000_019403`
- repo_path: `chapter-9/9.30.cpp`
- 触发详情: `avg_line_len=164.0`

```cpp
// The one parameter version of resize requires that the element type must support value initialization, or it must has a default constructor if it is a class type.
```

- 判定: ok
- 备注: 只有一行注释，无代码

---

## A014 · cpp · R2 · avg_line_len

- doc_id: `cpp_00006_015565`
- repo_path: `includes/BBL_config.hpp`
- 触发详情: `avg_line_len=176.2`

```cpp

#ifndef BBL_CONFIG_H_
#define BBL_CONFIG_H_

#include "../WAXM_config.h"

#define BBL_HAVE_CLOCK_GETTIME 	WAXM_HAVE_CLOCK_GETTIME
#define BBL_CPP_MULTITHREADING 	WAXM_CPP_MULTITHREADING

#define BBL_DEBUG_MODE WAXM_DEBUG_MODE


#define BBL_DO_NOT_SET_BBL_NODE_AS_VIRTUAL_CLASS 	1	//setting this option as 1 will save 4 or 8 bytes per node. It can be usefull to address large problems. However, you could not be able to create your own version of branch-and-bound node


#define BBL_USE_SHORT_INTEGER_TO_DEPTH_IN_BB_NODE 1 //setting this option as 1 will enable usage of short integers to store node deep. In general, short integers are enough to do the work in the most part of the case, but if you have a very large problem maybe you colud have a BB tree deeper than a short int can represent. Supposing 16 bits to short int, we could have in the maximum 65536 levels. Anyway, even in the case where your problem has more variables than it, all nodes can be pruned before reach this point. Moreover, usage of short ints only would affect the calculation of number of prunes by level (when user enable it). I suppose explorarton strategies would not be affect because we simulate data strutures to perform it (stack for depth and queue for width).



#define BBL_USE_SHORT_INTEGER_TO_NUMBER_OF_MY_BOUNDS_IN_BB_NODE 1	//setting this option as 1 will enable usage of short integers to and number of proper bounds (number of bounds set in the last branching) in the nodes (note, number of parent bounds still is a normal integer). In general, short integers are enough to do the work, but we can have some exception, for example, if you ahave the insane case where you are branching over more than 65536 variables in a single branching (supposin short integers having 16 bits).



#endif
```

- 判定: ok
- 备注: 纯宏配置，长注释行，代码价值有限

---

## A015 · cpp · R3 · base64_heavy

- doc_id: `cpp_00000_000012`
- repo_path: `src/point.cpp`
- 触发详情: `base64=0.407`

```cpp
﻿#include <iostream>
#include <string>
#include "point.h"
#include "cursor.h"
////////////////////////////////////////////////////////////////////////////////
Point Point::setPos(int px, int py)
{
    x = px;
    y = py;
    return *this;
}
////////////////////////////////////////////////////////////////////////////////
Point Point::print(string str) const
{
    SetCursorPosition(x, y);
    std::cout << str;
    return *this;
}
////////////////////////////////////////////////////////////////////////////////
Point Point::clear(void) const
{
    SetCursorPosition(x, y);
    std::cout << "  ";
    return *this;
}
////////////////////////////////////////////////////////////////////////////////
Point Point::setCursorHere(void) const
{
    SetCursorPosition(x, y);
    return *this;
}
////////////////////////////////////////////////////////////////////////////////
Point Point::move(int movement_x, int movement_y)
{
    x += movement_x;
    y += movement_y;
    return *this;
}
```

- 判定: fp
- 备注: 真实类实现，//// 分隔线被误判成 base64

---

## A016 · cpp · R1 · generated_marker

- doc_id: `cpp_00000_001839`
- repo_path: `include/UnityEngine/TextCore/LowLevel/GlyphPairAdjustmentRecord.hpp`
- 触发详情: `marker='Autogenerated'`

```cpp
// Autogenerated from CppHeaderCreator
// Created by Sc2ad
// =========================================================================
#pragma once
// Begin includes
#include "beatsaber-hook/shared/utils/typedefs.h"
#include "beatsaber-hook/shared/utils/byref.hpp"
// Including type: System.ValueType
#include "System/ValueType.hpp"
// Including type: UnityEngine.TextCore.LowLevel.GlyphAdjustmentRecord
#include "UnityEngine/TextCore/LowLevel/GlyphAdjustmentRecord.hpp"
// Including type: UnityEngine.TextCore.LowLevel.FontFeatureLookupFlags
#include "UnityEngine/TextCore/LowLevel/FontFeatureLookupFlags.hpp"
// Completed includes
// Type namespace: UnityEngine.TextCore.LowLevel
namespace UnityEngine::TextCore::LowLevel {
  // Forward declaring type: GlyphPairAdjustmentRecord
  struct GlyphPairAdjustmentRecord;
}
#include "beatsaber-hook/shared/utils/il2cpp-type-check.hpp"
DEFINE_IL2CPP_ARG_TYPE(::UnityEngine::TextCore::LowLevel::GlyphPairAdjustmentRecord, "UnityEngine.TextCore.LowLevel", "GlyphPairAdjustmentRecord");
// Type namespace: UnityEngine.TextCore.LowLevel
namespace UnityEngine::TextCore::LowLevel {
  // Size: 0x2C
  #pragma pack(push, 1)
  // WARNING Layout: Sequential may not be correctly taken into account!
  // Autogenerated type: UnityEngine.TextCore.LowLevel.GlyphPairAdjustmentRecord
  // [TokenAttribute] Offset: FFFFFFFF
  // [UsedByNativeCodeAttribute] Offset: 5BC52C
  // [DebuggerDisplayAttribute] Offset: 5BC52C
  struct GlyphPairAdjustmentRecord/*, public ::System::ValueType*/ {
    public:
    public:
    // [NativeNameAttribute] Offset: 0x5BD1F8
    // private UnityEngine.TextCore.LowLevel.GlyphAdjustmentRecord m_FirstAdjustmentRecord
    // Size: 0x14
    // Offset: 0x0
    ::UnityEngine::TextCore::LowLevel::GlyphAdjustmentRecord m_FirstAdjustmentRecord;
    // Field size check
    static_assert(sizeof(::UnityEngine::TextCore::LowLevel::GlyphAdjustmentRecord) == 0x14);
    // [NativeNameAttribute] Offset: 0x5BD244
    // private UnityEngine.TextCore.LowLevel.GlyphAdjustmentRecord m_SecondAdjustmentRecord
    // Size: 0x14
    // Offset: 0x14
    ::UnityEngine::TextCore::LowLevel::GlyphAdjustmentRecord m_SecondAdjustmentRecord;
    // Field size check
    static_assert(sizeof(::UnityEngine::TextCore::LowLevel::GlyphAdjustmentRecord) == 0x14);
    // private UnityEngine.TextCore.LowLevel.FontFeatureLookupFlags m_FeatureLookupFlags
    // Size: 0x4
    // Offset: 0x28
    ::UnityEngine::TextCore::LowLevel::FontFeatureLookupFlags m_FeatureLookupFlags;
    // Field size check
    static_assert(sizeof(::UnityEngine::TextCore::LowLevel::FontFeatureLookupFlags) == 0x4);
    public:
    // Creating value type constructor for type: GlyphPairAdjustmentRecord
    constexpr GlyphPairAdjustmentRecord(::UnityEngine::TextCore::LowLevel::GlyphAdjustmentRecord m_FirstAdjustmentRecord_ = {}, ::UnityEngine::TextCore::LowLevel::GlyphAdjustmentRecord m_SecondAdjustmentRecord_ = {}, ::UnityEngine::TextCore::LowLevel::FontFeatureLookupFlags m_FeatureLookupFlags_ = {}) noexcept : m_FirstAdjustmentRecord{m_FirstAdjustmentRecord_}, m_SecondAdjustmentRecord{m_SecondAdjustmentRecord_}, m_FeatureLookupFlags{m_FeatureLookupFlags_} {}
    // Creating interface conversion operator: operator ::System::ValueType
    operator ::System::ValueType() noexcept {
      return *reinterpret_cast<::System::ValueType*>(this);
    }
... (仅显示前 60 行)
```

- 判定: ok
- 备注: il2cpp 自动生成的结构体转储

---

## A017 · cpp · R3 · size_too_small

- doc_id: `cpp_00000_001878`
- repo_path: `QTP/views/clientview.cpp`
- 触发详情: `size=91`

```cpp
#include "clientview.h"

ClientView::ClientView(QWidget *parent) : QTableView(parent)
{

}
```

- 判定: ok
- 备注: 仅一个空构造函数

---

## A018 · cpp · R4 · tree_sitter_error_ratio

- doc_id: `cpp_00000_002023`
- repo_path: `opencascade/STEPEdit_EditSDR.hxx`
- 触发详情: `node_ratio=0.0623 byte_ratio=0.0220`

```cpp
// Created on: 1998-07-29
// Created by: <NAME>
// Copyright (c) 1998-1999 <NAME>
// Copyright (c) 1999-2014 OPEN CASCADE SAS
//
// This file is part of Open CASCADE Technology software library.
//
// This library is free software; you can redistribute it and/or modify it under
// the terms of the GNU Lesser General Public License version 2.1 as published
// by the Free Software Foundation, with special exception defined in the file
// OCCT_LGPL_EXCEPTION.txt. Consult the file LICENSE_LGPL_21.txt included in OCCT
// distribution for complete text of the license and disclaimer of any warranty.
//
// Alternatively, this file may be used under the terms of Open CASCADE
// commercial license or contractual agreement.

#ifndef _STEPEdit_EditSDR_HeaderFile
#define _STEPEdit_EditSDR_HeaderFile

#include <Standard.hxx>
#include <Standard_Type.hxx>

#include <IFSelect_Editor.hxx>
#include <Standard_Boolean.hxx>
#include <Standard_Integer.hxx>
class TCollection_AsciiString;
class IFSelect_EditForm;
class TCollection_HAsciiString;
class Standard_Transient;
class Interface_InterfaceModel;


class STEPEdit_EditSDR;
DEFINE_STANDARD_HANDLE(STEPEdit_EditSDR, IFSelect_Editor)

//! EditSDR is an Editor fit for a Shape Definition Representation
//! which designates a Product Definition
class STEPEdit_EditSDR : public IFSelect_Editor
{

public:

  
  Standard_EXPORT STEPEdit_EditSDR();
  
  Standard_EXPORT TCollection_AsciiString Label() const Standard_OVERRIDE;
  
  Standard_EXPORT Standard_Boolean Recognize (const Handle(IFSelect_EditForm)& form) const Standard_OVERRIDE;
  
  Standard_EXPORT Handle(TCollection_HAsciiString) StringValue (const Handle(IFSelect_EditForm)& form, const Standard_Integer num) const Standard_OVERRIDE;
  
  Standard_EXPORT Standard_Boolean Apply (const Handle(IFSelect_EditForm)& form, const Handle(Standard_Transient)& ent, const Handle(Interface_InterfaceModel)& model) const Standard_OVERRIDE;
  
  Standard_EXPORT Standard_Boolean Load (const Handle(IFSelect_EditForm)& form, const Handle(Standard_Transient)& ent, const Handle(Interface_InterfaceModel)& model) const Standard_OVERRIDE;




  DEFINE_STANDARD_RTTIEXT(STEPEdit_EditSDR,IFSelect_Editor)

... (仅显示前 60 行)
```

- 判定: fp
- 备注: OpenCASCADE 真实声明，导出宏造成解析误报

---

## A019 · cpp · R2 · alpha_frac

- doc_id: `cpp_00000_001310`
- repo_path: `Fujitsu/benchmarks/resnet/implementations/mxnet/3rdparty/tvm/src/contrib/random/sgx_random_engine.cc`
- 触发详情: `alpha=0.154`

```cpp
/*!
 *  Copyright (c) 2018 by Contributors
 * \file random/sgx_random_engine.h
 * \brief SGX trusted random engine
 */
#include <dmlc/logging.h>
#include <sgx_trts.h>
#include <algorithm>
#include <cmath>
#include "../../runtime/sgx/common.h"

namespace tvm {
namespace contrib {

/*!
 * \brief An interface for generating [tensors of] random numbers.
 */
class RandomEngine {
 public:
   /*!
    * \brief Creates a RandomEngine, suggesting the use of a provided seed.
    */
  explicit RandomEngine(unsigned seed) {
    LOG(WARNING) << "SGX RandomEngine does not support seeding.";
  }

   /*!
    * \brief Seeds the underlying RNG, if possible.
    */
  inline void Seed(unsigned seed) {
    LOG(WARNING) << "SGX RandomEngine does not support seeding.";
  }

   /*!
    * \return the seed associated with the underlying RNG.
    */
  inline unsigned GetSeed() const {
    LOG(WARNING) << "SGX RandomEngine does not support seeding.";
    return 0;
  }

   /*!
    * \return a random integer sampled from the RNG.
    */
  inline unsigned GetRandInt() {
    int rand_int;
    TVM_SGX_CHECKED_CALL(
        sgx_read_rand(reinterpret_cast<unsigned char*>(&rand_int), sizeof(int)));
    return rand_int;
  }

   /*!
    * \return a random integer sampled from Unif(low, high).
    */
  inline float GetUniform(float low, float high) {
    float max_int = static_cast<float>(std::numeric_limits<unsigned>::max());
    float unif01 = GetRandInt() / max_int;
    return low + unif01 * (high - low);
  }

... (仅显示前 60 行)
```

- 判定: fp
- 备注: TVM 真实实现，Doxygen 注释拉低字母占比

---

## A020 · cpp · R2 · cpp_copyright_only

- doc_id: `cpp_00000_000168`
- repo_path: `boost/boost/icl/type_traits/size.hpp`
- 触发详情: `comment_ratio=0.68`

```cpp
/*-----------------------------------------------------------------------------+    
Copyright (c) 2008-2009: <NAME>
+------------------------------------------------------------------------------+
   Distributed under the Boost Software License, Version 1.0.
      (See accompanying file LICENCE.txt or copy at
           http://www.boost.org/LICENSE_1_0.txt)
+-----------------------------------------------------------------------------*/
#ifndef BOOST_ICL_TYPE_TRAITS_SIZE_HPP_JOFA_080911
#define BOOST_ICL_TYPE_TRAITS_SIZE_HPP_JOFA_080911

namespace boost{ namespace icl
{
    template <class Type> struct size{ typedef std::size_t type; };
}} // namespace boost icl

#endif


```

- 判定: ok
- 备注: Boost 头文件，纯 type trait + vendor

---

## A021 · javascript · R4 · tree_sitter_error_ratio

- doc_id: `javascript_00000_001125`
- repo_path: `src/Components/School Exam/State Board.js`
- 触发详情: `node_ratio=0.0416 byte_ratio=0.0571`

```javascript
import React from "react"
import "./State Board.css"
import sb from "../../imgers/up board.jpeg"
const StateBoard=()=>{
    return(
        <div>
            <div className="navs"> 
            <h2> Welcome to State Board</h2>
               State Board
            <p1> Download all Class 10th and Class 12th previous year question paper of all Board </p1></div>
             <h4>Uttar Pradesh Board</h4>
             <div style={{display:"flex",marginLeft:"10%" ,marginRight:"10%"}}>
             <div class="card" style={{width:"20rem",height:"25rem"}}>
                 <img src={sb} className="img2" alt="..."/>
  <div class="card-body">
    <h5 class="card-title">Class 10</h5>
    <p class="card-text">Here You will get all previous year question paper of class 10th up board </p>
    <a href="#" class="btn btn-primary">Open Questions </a>
  </div>
</div>
<div style={{display:"flex",marginLeft:"10%" ,marginRight:"10%"}}>  
<div class="card" style={{width:"20rem",height:"25rem"}}>
                 <img src={sb} className="img2" alt="..."/>
  <div class="card-body">
    <h5 class="card-title">Class 12</h5>
    <p class="card-text">Here You will get all previous year question paper of class 12th up board </p>
    <a href="#" class="btn btn-primary">Open Questions </a>
  </div>
</div> </div>

             </div>
            
            
        </div>
    )
}
export default StateBoard;
```

- 判定: fp
- 备注: 真实 React 页面组件，仅少量 JSX 语法噪声

---

## A022 · javascript · R2 · alpha_frac

- doc_id: `javascript_00000_003719`
- repo_path: `src/components/ReactHumanBody/Colon.js`
- 触发详情: `alpha=0.144`

```javascript
import React, { Component } from 'react';
import Tooltip from '@material-ui/core/Tooltip';

class Colon extends Component {

    render() { const {onClick, fillColor} = this.props
        return (
          <Tooltip
            title="Colon"
            placement="right">
              <path
                id="colon"
                className="colon"
                fill={fillColor} onClick={onClick}
                fillOpacity="0.5"
                stroke="#787878"
                strokeWidth="0.5"
                d="M279.948,288.077l-0.987-4.124
                  l0.662-2.406v-6.873l0.325-3.093l-0.325-1.375v-6.874l-0.33-1.375v-5.154l-0.332-1.375l-0.993-2.406l-0.993-1.717l-0.662-0.688
                  l-1.988-0.688h-1.981l-1.656,0.688h-2.317l-2.313,2.063l-1.985,1.03l-2.316,1.718l-1.985,1.719l-0.994,1.375l-3.313,1.718
                  l-1.651,1.718l-0.663,1.031l-2.315,1.375l-1.656,1.718l-0.329,0.345l-0.993,0.344l-6.628,2.75l-2.316,0.344l-3.313,1.375h-1.986
                  l-2.318-0.688l-2.318-0.343l-1.986-1.03L225,268.491l-2-0.344l-1.656-0.688l-1.986-0.344l-2.315-1.031l-2.319-0.688l-1.324-0.687
                  l-1.653-0.687l-1.324-0.688l-1.656-1.375l-1.657-1.031l-1.32-0.687l-1.657-0.688l-3.646,0.344H198.5l-1.656,1.031l-1.656,1.03
                  l-2.316,2.062l-0.662,2.063l-1.323,2.063l-1.325,1.031l-1.324,2.748l-1.984,4.813l-0.331,2.749l-2.649,4.124l-0.993,2.406
                  l-0.331,3.437l-0.33,4.124l-0.993,3.093v5.156l0.662,2.062l0.331,2.406l0.662,4.469l0.993,3.779l2.317,4.469l3.979,2.405
                  l3.313,1.375h3.646l3.313-1.03l-0.009-3.095l0.33-2.062l-0.66-3.096l-0.331-1.718l-0.993-2.062v-3.438l-1.656-3.093l-0.663-1.031
                  l-0.662-4.123l0.662-2.404v-3.438l0.663-1.375v-2.405l2.649-2.063v-2.063l0.661-1.031l0.33-3.092l1.324-1.375l0.663-2.406
                  l-0.785-0.977l3.771,0.977l1.655,2.062l3.313,0.345l1.986,0.688l2.979,1.03h3.313l2.979,1.375l2.98,1.031h1.325l2.646,0.344
                  l2.98,1.031l2.979,0.344h3.646l1.322-0.344l2.979-1.375h3.313l1.984-2.063h2.648l1.653-1.031h1.654l2.649-1.375l3.313-0.344
                  l1.985-2.406l2.979-0.688l2.648-2.405l1.983-0.345l-0.658,2.063l0.99,2.406l-0.99,2.406v4.123l0.658,1.719l-0.658,2.406v2.748
                  l-0.993,1.375l0.329,2.406l-0.993,2.406l0.332,2.406v1.718l-0.993,1.718l-1.323,1.031v2.406l-1.658,1.718v1.718l-1.652,2.406
                  l-0.661,2.406l-1.654,1.718l-1.986,1.718l-0.66,2.063h-2.317l-0.661,1.718l-2.317,0.343h-2.315l-2.646,1.718H239.9l-1.654,1.718
                  l-1.655,0.688h-4.971l-1.656,0.687l-1.987,0.347l-0.993,1.718h-2.315l-2.318,1.031l-0.331,2.404l-0.102,0.13
                  c-0.239,2.772-0.256,6.608,0.665,9.534c4.396-0.555,8.8-0.787,13.218-0.863c0.131-0.386,0.308-0.764,0.521-1.123l-0.392-0.115
                  l-0.661-1.718l4.313-1.72l1.319-1.029l1.323-0.346l2.318-0.687l1.322-2.063l2.649-0.346h1.655l2.314-0.343l3.313-1.031l2.316-0.343
                  l2.317-0.344l1.656-2.406h2.646l1.656-2.063l1.323-1.375l2.646-3.438v-1.031l0.994-0.687v-1.375l2.319-2.406v-1.375l2.315-2.749
                  l0.329-3.093l1.987-2.749l0.993-2.063l-0.33-2.404l0.993-2.405l-0.331-4.468v-3.094L279.948,288.077z"/>
          </Tooltip>
        )
    }
}

export default Colon
```

- 判定: ok
- 备注: 主体是 SVG 路径坐标，代码量极少

---

## A023 · javascript · R5 · dup_5gram_ratio

- doc_id: `javascript_00000_001540`
- repo_path: `test/flow_node_parser/sample_data.js`
- 触发详情: `dup_ratio=0.470`

```javascript
module.exports.ProcessWithMixedFlowNodes = {
  id: 'process_engine_io_release',
  name: 'process_engine_io_release',
  isExecutable: 'true',
  'bpmn:laneSet': {
    'bpmn:lane': {
      id: 'Lane_1xzf0d3',
      name: 'Release Manager',
      'bpmn:flowNodeRef': ['release_durchfuehren',
        'ExclusiveSplitGateway_1',
        'EndEvent_0y6uwzm',
        'ParallelJoinGateway_1',
        'ParallelSplitGateway_1',
        'EndEvent_0eie6q6',
        'Task_1tfjjzx',
        'Task_0a4b1bm',
        'Task_0bbikg1',
        'ExclusiveJoinGateway_1',
        'ausserordentlicher_start',
        'jeden_donnerstag_start'
      ]
    }
  },
  'bpmn:userTask': {
    id: 'release_durchfuehren',
    name: 'Release durchführen?',
    'camunda:formKey': 'Form Key',
    'bpmn:extensionElements': {
      'camunda:formData': {
        'camunda:formField': {
          id: 'release_durchfuehren',
          label: 'Soll ein process-engine.io Release erstellt werden? ',
          type: 'boolean',
          defaultValue: ''
        }
      },
      'camunda:properties': {
        'camunda:property': {
          name: 'preferredControl',
          value: 'confirm'
        }
      }
    },
    'bpmn:incoming': 'SequenceFlow_0c373kd',
    'bpmn:outgoing': 'SequenceFlow_1oy0eez'
  },
  'bpmn:exclusiveGateway': [{
    id: 'ExclusiveSplitGateway_1',
    name: '',
    'bpmn:extensionElements': {
      'camunda:formData': ''
    },
    'bpmn:incoming': 'SequenceFlow_1oy0eez',
    'bpmn:outgoing': ['SequenceFlow_0qg5z1e', 'SequenceFlow_1ukf8v1']
  }, {
    id: 'ExclusiveJoinGateway_1',
    name: '',
    'bpmn:incoming': ['SequenceFlow_0qg5z1e', 'SequenceFlow_0z1m3md'],
    'bpmn:outgoing': 'SequenceFlow_07juolu'
  }],
... (仅显示前 60 行)
```

- 判定: ok
- 备注: BPMN 测试夹具数据，非代码

---

## A024 · javascript · R5 · dup_5gram_ratio

- doc_id: `javascript_00000_004963`
- repo_path: `tests/integration/serializers/json-api-serializer/associations/collection-test.js`
- 触发详情: `dup_ratio=0.386`

```javascript
import Schema from 'ember-cli-mirage/orm/schema';
import Db from 'ember-cli-mirage/db';
import SerializerRegistry from 'ember-cli-mirage/serializer-registry';
import { Model, hasMany, belongsTo, JSONAPISerializer } from 'ember-cli-mirage';
import { module, test } from 'qunit';

module('Integration | Serializers | JSON API Serializer | Associations | Collection', {
  beforeEach() {
    this.schema = new Schema(new Db(), {
      wordSmith: Model.extend({
        posts: hasMany('blogPost', { inverse: 'author' })
      }),
      blogPost: Model.extend({
        author: belongsTo('wordSmith', { inverse: 'posts' }),
        comments: hasMany('fineComment', { inverse: 'post' })
      }),
      fineComment: Model.extend({
        post: belongsTo('blogPost')
      })
    });
  }
});

test(`it includes all relationships for a collection, regardless of being included`, function(assert) {
  let registry = new SerializerRegistry(this.schema, {
    application: JSONAPISerializer
  });
  this.schema.wordSmiths.create({ firstName: 'Link', age: 123 });
  this.schema.wordSmiths.create({ firstName: 'Zelda', age: 456 });

  let collection = this.schema.wordSmiths.all();
  let result = registry.serialize(collection);

  assert.deepEqual(result, {
    data: [{
      type: 'word-smiths',
      id: '1',
      attributes: {
        'first-name': 'Link',
        age: 123
      },
      relationships: {
        'posts': {
          data: []
        }
      }
    }, {
      type: 'word-smiths',
      id: '2',
      attributes: {
        'first-name': 'Zelda',
        age: 456
      },
      relationships: {
        'posts': {
          data: []
        }
      }
    }]
  });
... (仅显示前 60 行)
```

- 判定: fp
- 备注: 真实集成测试与断言，重复来自用例结构

---

## A025 · javascript · R3 · base64_heavy

- doc_id: `javascript_00000_013624`
- repo_path: `docs/images/scenery-phet/faucetStop_png.js`
- 触发详情: `base64=0.688`

```javascript
/* eslint-disable */
import asyncLoader from '../../phet-core/js/asyncLoader.js';

const image = new Image();
const unlock = asyncLoader.createLock( image );
image.onload = unlock;
image.src = 'data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAkAAAAJCAYAAADgkQYQAAAACXBIWXMAAAsTAAALEwEAmpwYAAAAGXRFWHRTb2Z0d2FyZQBBZG9iZSBJbWFnZVJlYWR5ccllPAAAARhJREFUeNpMUL2Kg0AQnmiIp4KKkkKUYGNAsLDQ/l5A9BXS3VV3b3KvkOtSBKJPcOQttLvCn0KFBRGiiGRWrriB3dnZ7+Obb2YDfxGG4etut/vgOE6Z55mM4/idpmlCsQ29oij62u/3n5ZlgSzL8Hg8oCgKKMvyfL1eTywqeJqmnX3fhyAIwHVdME0TeJ6HYRg8XdfvW5ZlY8Mw4Hg8guM4IEkSYCvAf2iaBtq2jbYYIAjCCtKMvoBhmLUWRZG+vS01ibJACKHyK2GaprXu+x6WZbmztm1nSHxDhRc6BDVdVRVkWQZ5npOu697X6eI49lRV/TkcDgptQ4l1XRP0dLpcLsnm354U3FGMx8IWv0hMbrcbodhTgAEAs0d1OLz50qoAAAAASUVORK5CYII=';
export default image;
```

- 判定: ok
- 备注: base64 内联图片模块

---

## A026 · javascript · R2 · alpha_frac

- doc_id: `javascript_00000_015730`
- repo_path: `client/src/assets/icons/fontawesome/circle-o-notch.js`
- 触发详情: `alpha=0.219`

```javascript
/* eslint-disable */
var icon = require('vue-svgicon')
icon.register({
  'circle-o-notch': {
    width: 1792,
    height: 1792,
    viewBox: '0 0 1792 1792',
    data: '<path pid="0" d="M1760 896q0 176-68.5 336t-184 275.5-275.5 184-336 68.5-336-68.5-275.5-184-184-275.5T32 896q0-213 97-398.5T394 192 768 41v228q-221 45-366.5 221T256 896q0 130 51 248.5t136.5 204 204 136.5 248.5 51 248.5-51 204-136.5 136.5-204 51-248.5q0-230-145.5-406T1024 269V41q206 31 374 151t265 305.5 97 398.5z"/>'
  }
})
```

- 判定: ok
- 备注: 图标 SVG 路径数据

---

## A027 · javascript · R2 · avg_line_len

- doc_id: `javascript_00000_003526`
- repo_path: `data/js/54/a4/93/20/00/00.28.js`
- 触发详情: `avg_line_len=152.0`

```javascript
macDetailCallback("54a493200000/28",[{"d":"2019-07-27","t":"add","s":"ieee-mam.csv","a":"Domagkstr. 7 Kirchheim  DE 85551","c":"DE","o":"genua GmbH"}]);
```

- 判定: ok
- 备注: 单行数据回调，无逻辑

---

## A028 · javascript · R1 · generated_marker

- doc_id: `javascript_00000_002927`
- repo_path: `lib/rest/api/V2010.js`
- 触发详情: `marker='generated by'`

```javascript
'use strict';

/* jshint ignore:start */
/**
 * This code was generated by
 * \ / _    _  _|   _  _
 *  | (_)\/(_)(_|\/| |(/_  v1.0.0
 *       /       /
 */
/* jshint ignore:end */

var _ = require('lodash');  /* jshint ignore:line */
var AccountContext = require('./v2010/account').AccountContext;
var AccountList = require('./v2010/account').AccountList;
var Version = require('../../base/Version');  /* jshint ignore:line */


/* jshint ignore:start */
/**
 * Initialize the V2010 version of Api
 *
 * @property {Twilio.Api.V2010.AccountList} accounts - accounts resource
 * @property {Twilio.Api.V2010.AccountContext} account - account resource
 * @property {Twilio.Api.V2010.AccountContext.AddressList} addresses -
 *          addresses resource
 * @property {Twilio.Api.V2010.AccountContext.ApplicationList} applications -
 *          applications resource
 * @property {Twilio.Api.V2010.AccountContext.AuthorizedConnectAppList} authorizedConnectApps -
 *          authorizedConnectApps resource
 * @property {Twilio.Api.V2010.AccountContext.AvailablePhoneNumberCountryList} availablePhoneNumbers -
 *          availablePhoneNumbers resource
 * @property {Twilio.Api.V2010.AccountContext.BalanceList} balance -
 *          balance resource
 * @property {Twilio.Api.V2010.AccountContext.CallList} calls - calls resource
 * @property {Twilio.Api.V2010.AccountContext.ConferenceList} conferences -
 *          conferences resource
 * @property {Twilio.Api.V2010.AccountContext.ConnectAppList} connectApps -
 *          connectApps resource
 * @property {Twilio.Api.V2010.AccountContext.IncomingPhoneNumberList} incomingPhoneNumbers -
 *          incomingPhoneNumbers resource
 * @property {Twilio.Api.V2010.AccountContext.KeyList} keys - keys resource
 * @property {Twilio.Api.V2010.AccountContext.MessageList} messages -
 *          messages resource
 * @property {Twilio.Api.V2010.AccountContext.NewKeyList} newKeys -
 *          newKeys resource
 * @property {Twilio.Api.V2010.AccountContext.NewSigningKeyList} newSigningKeys -
 *          newSigningKeys resource
 * @property {Twilio.Api.V2010.AccountContext.NotificationList} notifications -
 *          notifications resource
 * @property {Twilio.Api.V2010.AccountContext.OutgoingCallerIdList} outgoingCallerIds -
 *          outgoingCallerIds resource
 * @property {Twilio.Api.V2010.AccountContext.QueueList} queues - queues resource
 * @property {Twilio.Api.V2010.AccountContext.RecordingList} recordings -
 *          recordings resource
 * @property {Twilio.Api.V2010.AccountContext.SigningKeyList} signingKeys -
 *          signingKeys resource
 * @property {Twilio.Api.V2010.AccountContext.SipList} sip - sip resource
 * @property {Twilio.Api.V2010.AccountContext.ShortCodeList} shortCodes -
 *          shortCodes resource
 * @property {Twilio.Api.V2010.AccountContext.TokenList} tokens - tokens resource
... (仅显示前 60 行)
```

- 判定: ok
- 备注: Twilio SDK 自动生成

---

## A029 · javascript · R3 · size_too_small

- doc_id: `javascript_00000_000119`
- repo_path: `packages/2025/06/05/index.js`
- 触发详情: `size=38`

```javascript
module.exports = new Date(2025, 5, 5)
```

- 判定: ok
- 备注: 一行 new Date，无有效代码

---

## A030 · javascript · R3 · base64_heavy

- doc_id: `javascript_00000_030826`
- repo_path: `help/botHelp.js`
- 触发详情: `base64=0.391`

````javascript
////////////////////////////////////////////////////////////////////////////////
const botHelp = "\n Here are the top level *help* areas: \
``` \
help                <-- Displays this help message\n \
help internet       <-- Displays help menu for internetworking related actions \
```";
module.exports.botHelp = botHelp;
////////////////////////////////////////////////////////////////////////////////
````

- 判定: ok
- 备注: 仅一段帮助文本字符串

---

## A031 · javascript · R3 · base64_heavy

- doc_id: `javascript_00000_007011`
- repo_path: `public/imgs/generator-script.paperjs/down-arrow.paper.js`
- 触发详情: `base64=0.382`

```javascript
// --> http://sketch.paperjs.org/#S/dVI9T8MwEP0rVpaAmkKLVIqMmNiYEAwMbQfjHHWU1Ea2QxKq/nfOcewmCLI477378DvfMZHsAAlNXkuwXCRZwlXu8BfThKtKafJA0kYUFtKtdKQ2xTcgeXt37wneIlouFgF2E2gbB5cRCoTriFpjmbZIYZE5xl7fRAVk7vnZhBcxo8OMVaSH8M6Fi5Gipy3628dqetzllzRt1ItRCs2QkNCQZ2bFxXErCX4G9geQ1lAPN/7ofwe3WTCxy0YibzPvYsL2YzgneCVE8EoZyCmxuoaB+iiq6tG9GvWPN9DGalXCW5FbQcl6Qv4b/aQKSUmqVS3zFJXT5dns1Qtwy+S+gmBbs7yoDSWrocYnZltKNjp4DvOc424EA26mLsad2bBYs5H+hxt3C1zSdw2s7HuYhG52px8=

var color = 'white'
var rsize = 68;
var cx = 100;
var cy = 100;
var tw = 110;
var th = 70;
var txstart = cx - tw/2;
var txend = cx + tw/2;
var thstart = cy - 5;
var thend = cy + th - 5;
var rxstart = cx - rsize/2;
var rxend = cx + rsize/2;
var rhstart = cy - rsize;
var rhend = cy;
new Path({
    segments:
    [
        [txstart, thstart],
        [cx, thend],
        [txend, thstart]
    ],
    closed: true,
    fillColor: color,
    strokeWidth: 7,
    strokeColor: color,
    strokeJoin: 'round',
})
new Path.Rectangle({
    radius: 5,
    point: [rxstart, rhstart - 10],
    size: [rsize, rsize + 10],
    fillColor: color,
})
```

- 判定: fp
- 备注: paper.js 绘图脚本，base64 由文档链接误触发

---

## A032 · javascript · R2 · alpha_frac

- doc_id: `javascript_00000_003455`
- repo_path: `packages/tools/f-vue-icons/icons/ReviewIcon.js`
- 触发详情: `alpha=0.239`

```javascript
import _mergeJSXProps from "babel-helper-vue-jsx-merge-props";
export default {
  name: 'ReviewIcon',
  props: {},
  functional: true,
  render: function render(h, ctx) {
    var attrs = ctx.data.attrs || {};
    ctx.data.attrs = attrs;
    return h("svg", _mergeJSXProps([{
      attrs: {
        xmlns: "http://www.w3.org/2000/svg",
        viewBox: "0 0 16 16"
      },
      "class": "c-ficon c-ficon--review"
    }, ctx.data]), [h("path", {
      attrs: {
        fill: "#333",
        d: "M7.432 6.16a.333.333 0 0 1-.25.183l-1.27.185.919.895a.333.333 0 0 1 .096.295L6.71 8.982l1.135-.597a.333.333 0 0 1 .31 0l1.135.597-.217-1.264a.333.333 0 0 1 .096-.295l.919-.895-1.27-.185a.333.333 0 0 1-.25-.182L8 5.01l-.568 1.15zm.27-2.05a.333.333 0 0 1 .597 0l.789 1.599 1.764.256c.273.04.382.376.185.57L9.76 7.777l.301 1.757a.333.333 0 0 1-.484.351L8 9.056l-1.577.83a.333.333 0 0 1-.484-.351l.3-1.757-1.276-1.244a.333.333 0 0 1 .185-.569l1.764-.256.79-1.599zm-4.23 7.953a3.853 3.853 0 0 1 2.195-.73H13a.333.333 0 0 0 .333-.333V3A.333.333 0 0 0 13 2.667H3A.333.333 0 0 0 2.667 3v9.867c.225-.303.496-.574.804-.804zM13 2a1 1 0 0 1 1 1v8a1 1 0 0 1-1 1H5.672a3.179 3.179 0 0 0-1.806.6 3.235 3.235 0 0 0-1.21 1.814c-.094.382-.656.313-.656-.08V3a1 1 0 0 1 1-1h10z"
      }
    })]);
  }
};
```

- 判定: ok
- 备注: 图标组件，主体为 path 数据

---

## A033 · javascript · R1 · generated_marker

- doc_id: `javascript_00000_002577`
- repo_path: `js/http_client/v1/test/api/ProjectsV1Api.spec.js`
- 触发详情: `marker='generated by'`

```javascript
// Copyright 2018-2022 Polyaxon, Inc.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//      http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

/**
 * Polyaxon SDKs and REST API specification.
 * Polyaxon SDKs and REST API specification.
 *
 * The version of the OpenAPI document: 1.18.2
 * Contact: <EMAIL>
 *
 * NOTE: This class is auto generated by OpenAPI Generator (https://openapi-generator.tech).
 * https://openapi-generator.tech
 * Do not edit the class manually.
 *
 */

(function(root, factory) {
  if (typeof define === 'function' && define.amd) {
    // AMD.
    define(['expect.js', process.cwd()+'/src/index'], factory);
  } else if (typeof module === 'object' && module.exports) {
    // CommonJS-like environments that support module.exports, like Node.
    factory(require('expect.js'), require(process.cwd()+'/src/index'));
  } else {
    // Browser globals (root is window)
    factory(root.expect, root.PolyaxonSdk);
  }
}(this, function(expect, PolyaxonSdk) {
  'use strict';

  var instance;

  beforeEach(function() {
    instance = new PolyaxonSdk.ProjectsV1Api();
  });

  var getProperty = function(object, getter, property) {
    // Use getter method if present; otherwise, get the property directly.
    if (typeof object[getter] === 'function')
      return object[getter]();
    else
      return object[property];
  }

  var setProperty = function(object, setter, property, value) {
    // Use setter method if present; otherwise, set the property directly.
    if (typeof object[setter] === 'function')
      object[setter](value);
    else
... (仅显示前 60 行)
```

- 判定: ok
- 备注: OpenAPI 自动生成的测试

---

## A034 · javascript · R2 · avg_line_len

- doc_id: `javascript_00000_003927`
- repo_path: `docs/reference/html/search/functions_f.js`
- 触发详情: `avg_line_len=109.8`

```javascript
var searchData=
[
  ['qacommentsismonitored_3837',['QACommentsIsMonitored',['../class_reddit_1_1_controllers_1_1_comments.html#a1e4dabfccf0e0a32654d7255e0aeda17',1,'Reddit::Controllers::Comments']]],
  ['qareplies_3838',['QAReplies',['../class_reddit_tests_1_1_controller_tests_1_1_comment_tests.html#a85af18903f36acaa320e36b784464ee9',1,'RedditTests.ControllerTests.CommentTests.QAReplies()'],['../class_reddit_tests_1_1_controller_tests_1_1_post_tests.html#ace45a52ef29e998858da206e03584c1f',1,'RedditTests.ControllerTests.PostTests.QAReplies()']]]
];
```

- 判定: ok
- 备注: Doxygen 搜索索引数据，非代码

---

## A035 · javascript · R1 · vendor_path

- doc_id: `javascript_00000_002917`
- repo_path: `test/dist/lib/index.js`
- 触发详情: `repo_path=test/dist/lib/index.js`

```javascript
"use strict";
var __importStar = (this && this.__importStar) || function (mod) {
    if (mod && mod.__esModule) return mod;
    var result = {};
    if (mod != null) for (var k in mod) if (Object.hasOwnProperty.call(mod, k)) result[k] = mod[k];
    result["default"] = mod;
    return result;
};
Object.defineProperty(exports, "__esModule", { value: true });
var git_1 = require("./git");
var fs_extra_1 = require("fs-extra");
var writer_1 = require("./writer");
var path_1 = require("path");
var interface_1 = require("./interface");
var package_1 = require("./package");
var chalkDep = __importStar(require("chalk"));
var chalk = chalkDep.default.constructor({ enabled: true, level: 1 });
var defaultOptions = {
    repoUrl: '',
    repoType: interface_1.RepoType.git,
    file: 'CHANGELOG.md',
    projectName: 'No Project Name Found',
    version: '0.0.0',
};
var log = function (message) { return console.info("[changelog-generator] => " + message); };
function ensureDefaultOptions(options) {
    if (!options.file)
        options.file = defaultOptions.file;
    if (!options.repoUrl)
        options.repoUrl = defaultOptions.repoUrl;
    if (!options.repoType)
        options.repoType = defaultOptions.repoType;
    if (!options.version)
        options.version = defaultOptions.version;
    if (!options.projectName)
        options.projectName = defaultOptions.projectName;
}
function generate(options, commitsList) {
    if (options === void 0) { options = defaultOptions; }
    if (commitsList === void 0) { commitsList = null; }
    package_1.getOptionsFromPackage(options);
    ensureDefaultOptions(options);
    var commits = commitsList || git_1.gitAllCommits(options);
    if (commits && commits.length < 1) {
        log('found no commits to generate from');
        return;
    }
    var changelogPath = path_1.join(process.cwd(), options.file);
    var changelogDirectoryPath = path_1.dirname(changelogPath);
    if (!fs_extra_1.existsSync(changelogDirectoryPath)) {
        log("creating changelog directory at: '" + chalk.gray(changelogDirectoryPath) + "'");
        try {
            fs_extra_1.ensureDirSync(changelogDirectoryPath);
        }
        catch (error) {
            log(error);
        }
    }
    var md = writer_1.getMarkdown(options, commits);
    try {
... (仅显示前 60 行)
```

- 判定: ok
- 备注: 编译产物 dist 目录

---

## A036 · javascript · R1 · vendor_path

- doc_id: `javascript_00000_001443`
- repo_path: `dist/lib-esm/date/age.js`
- 触发详情: `repo_path=dist/lib-esm/date/age.js`

```javascript
/**
 * Returns the difference, in years, between the two parameters.
 * If the second parameter, which is optional, is omitted, then the default value is the value returned by the function Today()
 * @param {Date} dateFrom
 * @param {Date} dateTo
 * @return number
 */
import { DateTime } from "luxon";
import { today } from "../date/today";
export var age = function (dateFrom, dateTo) {
  if (dateTo === undefined) {
    dateTo = today();
  }
  return Math.trunc(
    DateTime.fromJSDate(dateTo).diff(DateTime.fromJSDate(dateFrom), "years")
      .years
  );
};
//# sourceMappingURL=age.js.map
```

- 判定: ok
- 备注: 构建产物 dist，单函数

---

## A037 · javascript · R3 · size_too_small

- doc_id: `javascript_00000_004866`
- repo_path: `tests/await binary left/input.js`
- 触发详情: `size=64`

```javascript
async function(left, right) {
	return await left() + right();
}
```

- 判定: ok
- 备注: 三行片段，无完整逻辑

---

## A038 · javascript · R5 · dup_5gram_ratio

- doc_id: `javascript_00000_005359`
- repo_path: `tools/generator-fluid/test/testApp.js`
- 触发详情: `dup_ratio=0.398`

```javascript
/*!
 * Copyright (c) Microsoft Corporation. All rights reserved.
 * Licensed under the MIT License.
 */

const path = require("path");
const assert = require("yeoman-assert");
const helpers = require("yeoman-test");
const shell = require('shelljs');

describe("Yo fluid", function () {
    // increasing the timeout, since generation can sometimes exceed the default 2000ms.
    this.timeout(10000);

    describe("Unit", () => {
        describe("View - React - advanced", () => {
            let runContext;
            let oldCwd;
            before(() => {
                oldCwd = process.cwd();
                runContext = helpers.run(path.join(__dirname, "../app/index.js"))
                    .withPrompts({
                        dataObjectName: "foobar",
                        viewFramework: "react",
                        scaffolding: "advanced",
                    });
                return runContext;
            });

            it("Produces the expected files", () => {
                const expectedFiles = [
                    "src/dataObject.tsx",
                    "src/index.ts",
                    "src/interface.ts",
                    "src/view.tsx",
                    ".gitignore",
                    ".npmrc",
                    "jest-puppeteer.config.js",
                    "jest.config.js",
                    "package.json",
                    "README.md",
                    "tsconfig.json",
                    "webpack.config.js",
                ]
                assert.file(expectedFiles);

                const unexpectedFiles = [
                    "src/dataObject.ts",
                    "src/view.ts",
                ]
                assert.noFile(unexpectedFiles);
            });

            after(() => {
                process.chdir(oldCwd);
                runContext.cleanTestDirectory();
            });
        });

        describe("View - React - beginner", () => {
... (仅显示前 60 行)
```

- 判定: fp
- 备注: 真实 yeoman 生成器测试，重复来自 describe 模板

---

## A039 · javascript · R4 · tree_sitter_error_ratio

- doc_id: `javascript_00000_000887`
- repo_path: `test/api/auth.js`
- 触发详情: `node_ratio=0.0004 byte_ratio=1.0000`

```javascript
'use strict';

/**
 * Log in - call '/api/auth/login' API endpoint
 *
 * @param {object} agent SuperAgent is in the interface so other tests preparing data could provide their agent. Useful when agent holds a state (for ex session).
 * @param {string} email E-mail
 * @param {string} password Password
 * @param {string} expectedHttpCode Expected HTTP code
 *
 * @returns {Promise<Object>} SuperAgent response object
 *
 * @private
 */
const _login = async function (agent, email, password, expectedHttpCode) {
    const path = '/api/auth/login';

    const a = agent
        .post(path)
        .set('Content-Type', 'application/json')
        .send({
            email: email,
            password: password
        })
        .expect(expectedHttpCode)
        .expect('Content-Type', /json/);

    if (expectedHttpCode === 200) {
        a.expect('set-cookie', /.*\.sid=.*; Path=\/api; Expires=.*; HttpOnly/);
    }

    return a;
};

const login = async function (agent, email, password) {
    return _login(agent, email, password, 200);
};

const _loginId = async function (agent, token, clientCert, expectedHttpCode) {
    const path = '/api/auth/id';

    const a = agent
        .post(path)
        .set('Content-Type', 'application/json');

    if (clientCert) {
        a.set('X-SSL-Client-Cert', clientCert);
    }

    if (token) {
        a.send({token: token});
    }

    return a.expect(expectedHttpCode)
        .expect('Content-Type', /json/)
        .then(function (res, err) {
            if (err) return err;
            const data = res.body.data;
            if (data && !data.token && !data.hash) {
                a.expect('set-cookie', /.*\.sid=.*; Path=\/api; Expires=.*; HttpOnly/);
... (仅显示前 60 行)
```

- 判定: fp
- 备注: 有效测试辅助代码，byte_ratio=1.0 属指标异常

---

## A040 · javascript · R2 · avg_line_len

- doc_id: `javascript_00000_004173`
- repo_path: `data/js/00/50/c2/eb/f0/00.36.js`
- 触发详情: `avg_line_len=156.0`

```javascript
deepmacDetailCallback("0050c2ebf000/36",[{"a":"HIGH TECH CAMPUS 9 EINDHOVEN  NL 5656 AE","o":"CIVOLUTION","d":"2011-10-16","t":"add","s":"ieee","c":"AE"}]);
```

- 判定: ok
- 备注: 单行数据回调，无逻辑

---

## A041 · python · R4 · tree_sitter_error_ratio

- doc_id: `python_00000_000540`
- repo_path: `apps/interactor/tests/commander/commands/test_animations.py`
- 触发详情: `node_ratio=0.0032 byte_ratio=1.0000`

```python
# coding: spec

from interactor.commander.store import store, load_commands

from photons_app.mimic.event import Events
from photons_app import helpers as hp

from photons_canvas.points.simple_messages import Set64

from unittest import mock
import pytest


@pytest.fixture()
def store_clone():
    load_commands()
    return store.clone()


@pytest.fixture()
def final_future():
    fut = hp.create_future()
    try:
        yield fut
    finally:
        fut.cancel()


@pytest.fixture()
async def sender(devices, final_future):
    async with devices.for_test(final_future) as sender:
        yield sender


@pytest.fixture()
async def make_server(store_clone, server_wrapper, FakeTime, MockedCallLater, sender, final_future):
    with FakeTime() as t:
        async with MockedCallLater(t) as m:
            async with server_wrapper(store_clone, sender, final_future) as server:
                yield server, m


@pytest.fixture()
def server(make_server):
    return make_server[0]


@pytest.fixture()
def m(make_server):
    return make_server[1]


@pytest.fixture(autouse=True)
def set_async_timeout(request):
    request.applymarker(pytest.mark.async_timeout(15))


describe "Animation Commands":

    async it "can get info and help", server, m:
... (仅显示前 60 行)
```

- 判定: fp
- 备注: 有效 pytest 用例与 fixture，ratio 指标异常

---

## A042 · python · R2 · alpha_frac

- doc_id: `python_00000_001054`
- repo_path: `tests/asp/weakConstraints/testcase13.bug.weakconstraints.gringo.test.py`
- 触发详情: `alpha=0.109`

```python
input = """
2 18 3 0 3 19 20 21
1 1 1 0 18
2 23 3 0 3 19 24 25
1 1 2 1 21 23
3 5 21 19 20 24 25 0 0
6 0 5 5 21 19 20 24 25 1 1 1 1 1
0
21 a
19 b
20 c
24 d
25 e
28 f
0
B+
0
B-
1
0
1
"""
output = """
COST 1@1
"""
```

- 判定: ok
- 备注: 只有测试输入/输出文本，无代码

---

## A043 · python · R3 · size_too_small

- doc_id: `python_00000_000318`
- repo_path: `a2.py`
- 触发详情: `size=13`

```python
print('222')
```

- 判定: ok
- 备注: 一行 print

---

## A044 · python · R3 · base64_heavy

- doc_id: `python_00000_022412`
- repo_path: `intered/bin/django-admin.py`
- 触发详情: `base64=0.426`

```python
#!/home/allen/Documents/TamarawTechProjects/interedregistration/intered/bin/python3
from django.core import management

if __name__ == "__main__":
    management.execute_from_command_line()
```

- 判定: ok
- 备注: 三行启动脚本，无有效代码

---

## A045 · python · R3 · base64_heavy

- doc_id: `python_00000_028884`
- repo_path: `src/classes/demo.py`
- 触发详情: `base64=0.345`

```python
import os
file=open("C:/Users/michael.duran\OneDrive - <NAME>/Documents/Audisoft/Thomas/Inmofianza/TeamQA/SeleniumInmofianza/src/classes/datos.txt","w") 
file.write("Primera línea" + os.linesep)
file.write("Segunda línea")
file.close()
```

- 判定: ok
- 备注: 写文件示例，硬编码本机路径

---

## A046 · python · R2 · py_no_effective_code

- doc_id: `python_00000_001303`
- repo_path: `base3_plus.py`
- 触发详情: ``

```python
"""
 @Time    : 201/21/19 10:47
 @Author  : TaylorMei
 @Email   : <EMAIL>
 
 @Project : iccv
 @File    : base3_plus.py
 @Function:
 
"""
```

- 判定: ok
- 备注: 仅有文档字符串

---

## A047 · python · R1 · vendor_path

- doc_id: `python_00000_001053`
- repo_path: `Lib/site-packages/astroid/brain/brain_numpy_core_multiarray.py`
- 触发详情: `repo_path=Lib/site-packages/astroid/brain/brain_numpy_core_multiarray.py`

```python
# Copyright (c) 2019-2020 hippo91 <<EMAIL>>
# Copyright (c) 2020 <NAME> <<EMAIL>>
# Copyright (c) 2021 <NAME> <<EMAIL>>
# Copyright (c) 2021 <NAME> <<EMAIL>>

# Licensed under the LGPL: https://www.gnu.org/licenses/old-licenses/lgpl-2.1.en.html
# For details: https://github.com/PyCQA/astroid/blob/main/LICENSE


"""Astroid hooks for numpy.core.multiarray module."""

import functools

from astroid.brain.brain_numpy_utils import infer_numpy_member, looks_like_numpy_member
from astroid.brain.helpers import register_module_extender
from astroid.builder import parse
from astroid.inference_tip import inference_tip
from astroid.manager import AstroidManager
from astroid.nodes.node_classes import Attribute, Name


def numpy_core_multiarray_transform():
    return parse(
        """
    # different functions defined in multiarray.py
    def inner(a, b):
        return numpy.ndarray([0, 0])

    def vdot(a, b):
        return numpy.ndarray([0, 0])
        """
    )


register_module_extender(
    AstroidManager(), "numpy.core.multiarray", numpy_core_multiarray_transform
)


METHODS_TO_BE_INFERRED = {
    "array": """def array(object, dtype=None, copy=True, order='K', subok=False, ndmin=0):
            return numpy.ndarray([0, 0])""",
    "dot": """def dot(a, b, out=None):
            return numpy.ndarray([0, 0])""",
    "empty_like": """def empty_like(a, dtype=None, order='K', subok=True):
            return numpy.ndarray((0, 0))""",
    "concatenate": """def concatenate(arrays, axis=None, out=None):
            return numpy.ndarray((0, 0))""",
    "where": """def where(condition, x=None, y=None):
            return numpy.ndarray([0, 0])""",
    "empty": """def empty(shape, dtype=float, order='C'):
            return numpy.ndarray([0, 0])""",
    "bincount": """def bincount(x, weights=None, minlength=0):
            return numpy.ndarray([0, 0])""",
    "busday_count": """def busday_count(begindates, enddates, weekmask='1111100', holidays=[], busdaycal=None, out=None):
            return numpy.ndarray([0, 0])""",
    "busday_offset": """def busday_offset(dates, offsets, roll='raise', weekmask='1111100', holidays=None, busdaycal=None, out=None):
            return numpy.ndarray([0, 0])""",
    "can_cast": """def can_cast(from_, to, casting='safe'):
            return True""",
... (仅显示前 60 行)
```

- 判定: ok
- 备注: site-packages 第三方库，vendor 去重

---

## A048 · python · R1 · generated_marker

- doc_id: `python_00000_001022`
- repo_path: `bluebottle/tasks/migrations/0012_merge.py`
- 触发详情: `marker='Generated by'`

```python
# -*- coding: utf-8 -*-
# Generated by Django 1.9.6 on 2016-09-27 15:35
from __future__ import unicode_literals

from django.db import migrations


class Migration(migrations.Migration):

    dependencies = [
        ('tasks', '0011_auto_20160919_1508'),
        ('tasks', '0011_auto_20160920_1019'),
    ]

    operations = [
    ]
```

- 判定: ok
- 备注: Django 生成的空迁移

---

## A049 · python · R2 · avg_line_len

- doc_id: `python_00000_017532`
- repo_path: `UW_System/UW_System/UW_System/spiders/uw_system.py`
- 触发详情: `avg_line_len=126.4`

```python
from scrapy import Spider
from scrapy.spiders import CrawlSpider, Rule
from scrapy.selector import Selector
from scrapy.contrib.spiders import CrawlSpider, Rule
from scrapy.contrib.linkextractors.sgml import SgmlLinkExtractor
from scrapy.linkextractors import LinkExtractor
import scrapy
from scrapy.spidermiddlewares.httperror import HttpError
from twisted.internet.error import DNSLookupError
from twisted.internet.error import TimeoutError, TCPTimedOutError
from w3lib.html import remove_tags
from UW_System.items import UwSystemItem



class uw_system( scrapy.Spider ):

    name = 'uw_system'
    allowed_domains = ['wisconsin.edu']

    start_urls = [

            "https://www.wisconsin.edu/transfer/wizards/?tis=edu.uwsa.tis.Wizards.JSP%252FequivalencyReport.do%253Bjsessionid%253D310EE116C932F326F4DB0D473D13D51B&tispage=2&fromField=nothingChanged&fromInstitutionId=4684&reqType=C&toInstitutionId=4690&departmentId=0701&submitButton=Match+All+Courses", 

            "https://www.wisconsin.edu/transfer/wizards/?tis=edu.uwsa.tis.Wizards.JSP%252FequivalencyReport.do%253Bjsessionid%253D310EE116C932F326F4DB0D473D13D51B&tispage=2&fromField=nothingChanged&fromInstitutionId=4684&reqType=C&toInstitutionId=4690&departmentId=0502&submitButton=Match+All+Courses",
"https://www.wisconsin.edu/transfer/wizards/?tis=edu.uwsa.tis.Wizards.JSP%252FequivalencyReport.do%253Bjsessionid%253D310EE116C932F326F4DB0D473D13D51B&tispage=2&fromField=nothingChanged&fromInstitutionId=4684&reqType=C&toInstitutionId=4690&departmentId=1001&submitButton=Match+All+Courses",
"https://www.wisconsin.edu/transfer/wizards/?tis=edu.uwsa.tis.Wizards.JSP%252FequivalencyReport.do%253Bjsessionid%253D310EE116C932F326F4DB0D473D13D51B&tispage=2&fromField=nothingChanged&fromInstitutionId=4684&reqType=C&toInstitutionId=4690&departmentId=2211&submitButton=Match+All+Courses",
"https://www.wisconsin.edu/transfer/wizards/?tis=edu.uwsa.tis.Wizards.JSP%252FequivalencyReport.do%253Bjsessionid%253D310EE116C932F326F4DB0D473D13D51B&tispage=2&fromField=nothingChanged&fromInstitutionId=4684&reqType=C&toInstitutionId=4690&departmentId=2212&submitButton=Match+All+Courses",
"https://www.wisconsin.edu/transfer/wizards/?tis=edu.uwsa.tis.Wizards.JSP%252FequivalencyReport.do%253Bjsessionid%253D310EE116C932F326F4DB0D473D13D51B&tispage=2&fromField=nothingChanged&fromInstitutionId=4684&reqType=C&toInstitutionId=4690&departmentId=2202&submitButton=Match+All+Courses",
"https://www.wisconsin.edu/transfer/wizards/?tis=edu.uwsa.tis.Wizards.JSP%252FequivalencyReport.do%253Bjsessionid%253D310EE116C932F326F4DB0D473D13D51B&tispage=2&fromField=nothingChanged&fromInstitutionId=4684&reqType=C&toInstitutionId=4690&departmentId=1003&submitButton=Match+All+Courses",
"https://www.wisconsin.edu/transfer/wizards/?tis=edu.uwsa.tis.Wizards.JSP%252FequivalencyReport.do%253Bjsessionid%253D310EE116C932F326F4DB0D473D13D51B&tispage=2&fromField=nothingChanged&fromInstitutionId=4684&reqType=C&toInstitutionId=4690&departmentId=1002&submitButton=Match+All+Courses",
"https://www.wisconsin.edu/transfer/wizards/?tis=edu.uwsa.tis.Wizards.JSP%252FequivalencyReport.do%253Bjsessionid%253D310EE116C932F326F4DB0D473D13D51B&tispage=2&fromField=nothingChanged&fromInstitutionId=4684&reqType=C&toInstitutionId=4690&departmentId=1911&submitButton=Match+All+Courses",
"https://www.wisconsin.edu/transfer/wizards/?tis=edu.uwsa.tis.Wizards.JSP%252FequivalencyReport.do%253Bjsessionid%253D310EE116C932F326F4DB0D473D13D51B&tispage=2&fromField=nothingChanged&fromInstitutionId=4684&reqType=C&toInstitutionId=4690&departmentId=0517&submitButton=Match+All+Courses",
"https://www.wisconsin.edu/transfer/wizards/?tis=edu.uwsa.tis.Wizards.JSP%252FequivalencyReport.do%253Bjsessionid%253D310EE116C932F326F4DB0D473D13D51B&tispage=2&fromField=nothingChanged&fromInstitutionId=4684&reqType=C&toInstitutionId=4690&departmentId=0401&submitButton=Match+All+Courses",
"https://www.wisconsin.edu/transfer/wizards/?tis=edu.uwsa.tis.Wizards.JSP%252FequivalencyReport.do%253Bjsessionid%253D310EE116C932F326F4DB0D473D13D51B&tispage=2&fromField=nothingChanged&fromInstitutionId=4684&reqType=C&toInstitutionId=4690&departmentId=1905&submitButton=Match+All+Courses",
"https://www.wisconsin.edu/transfer/wizards/?tis=edu.uwsa.tis.Wizards.JSP%252FequivalencyReport.do%253Bjsessionid%253D310EE116C932F326F4DB0D473D13D51B&tispage=2&fromField=nothingChanged&fromInstitutionId=4684&reqType=C&toInstitutionId=4690&departmentId=2213&submitButton=Match+All+Courses",
"https://www.wisconsin.edu/transfer/wizards/?tis=edu.uwsa.tis.Wizards.JSP%252FequivalencyReport.do%253Bjsessionid%253D310EE116C932F326F4DB0D473D13D51B&tispage=2&fromField=nothingChanged&fromInstitutionId=4684&reqType=C&toInstitutionId=4690&departmentId=0863&submitButton=Match+All+Courses",
"https://www.wisconsin.edu/transfer/wizards/?tis=edu.uwsa.tis.Wizards.JSP%252FequivalencyReport.do%253Bjsessionid%253D310EE116C932F326F4DB0D473D13D51B&tispage=2&fromField=nothingChanged&fromInstitutionId=4684&reqType=C&toInstitutionId=4690&departmentId=0829&submitButton=Match+All+Courses",
"https://www.wisconsin.edu/transfer/wizards/?tis=edu.uwsa.tis.Wizards.JSP%252FequivalencyReport.do%253Bjsessionid%253D310EE116C932F326F4DB0D473D13D51B&tispage=2&fromField=nothingChanged&fromInstitutionId=4684&reqType=C&toInstitutionId=4690&departmentId=0877&submitButton=Match+All+Courses",
"https://www.wisconsin.edu/transfer/wizards/?tis=edu.uwsa.tis.Wizards.JSP%252FequivalencyReport.do%253Bjsessionid%253D310EE116C932F326F4DB0D473D13D51B&tispage=2&fromField=nothingChanged&fromInstitutionId=4684&reqType=C&toInstitutionId=4690&departmentId=1220&submitButton=Match+All+Courses",
"https://www.wisconsin.edu/transfer/wizards/?tis=edu.uwsa.tis.Wizards.JSP%252FequivalencyReport.do%253Bjsessionid%253D310EE116C932F326F4DB0D473D13D51B&tispage=2&fromField=nothingChanged&fromInstitutionId=4684&reqType=C&toInstitutionId=4690&departmentId=1506&submitButton=Match+All+Courses",
"https://www.wisconsin.edu/transfer/wizards/?tis=edu.uwsa.tis.Wizards.JSP%252
... (截断)
```

- 判定: ok
- 备注: 以硬编码 URL 列表为主，逻辑量小

---

## A050 · python · R5 · dup_5gram_ratio

- doc_id: `python_00000_003834`
- repo_path: `tests/integration/test_streaming_e2e.py`
- 触发详情: `dup_ratio=0.415`

```python
"""Streaming integration tests."""
# pylint:disable=no-self-use,invalid-name,too-many-arguments,too-few-public-methods,line-too-long
# pylint:disable=too-many-statements,too-many-locals,too-many-lines
import threading
import time
import json
from queue import Queue
from splitio.client.factory import get_factory
from tests.helpers.mockserver import SSEMockServer, SplitMockServer

try:  # try to import python3 names. fallback to python2
    from urllib.parse import parse_qs
except ImportError:
    from urlparse import parse_qs


class StreamingIntegrationTests(object):
    """Test streaming operation and failover."""

    def test_happiness(self):
        """Test initialization & splits/segment updates."""
        auth_server_response = {
            'pushEnabled': True,
            'token': ('<KEY>
                      '<KEY>'
                      '<KEY>'
                      '<KEY>'
                      '<KEY>'
                      '<KEY>'
                      'dGE6cHVibGlzaGVyc1wiXX0iLCJ4LWFibHktY2xpZW50SWQiOiJjbGllbnRJZCIsImV4c'
                      'CI6MTYwNDEwMDU5MSwiaWF0IjoxNjA0MDk2OTkxfQ.aP9BfR534K6J9h8gfDWg_CQgpz5E'
                      'vJh17WlOlAKhcD0')
        }

        split_changes = {
            -1: {
                'since': -1,
                'till': 1,
                'splits': [make_simple_split('split1', 1, True, False, 'on', 'user', True)]
            },
            1: {
                'since': 1,
                'till': 1,
                'splits': []
            }
        }

        segment_changes = {}
        split_backend_requests = Queue()
        split_backend = SplitMockServer(split_changes, segment_changes, split_backend_requests,
                                        auth_server_response)
        sse_requests = Queue()
        sse_server = SSEMockServer(sse_requests)

        split_backend.start()
        sse_server.start()
        sse_server.publish(make_initial_event())
        sse_server.publish(make_occupancy('control_pri', 2))
        sse_server.publish(make_occupancy('control_sec', 2))

... (仅显示前 60 行)
```

- 判定: fp
- 备注: 真实集成测试，重复来自用例结构

---

## A051 · python · R2 · py_stub_only

- doc_id: `python_00000_000950`
- repo_path: `router.example.py`
- 触发详情: ``

```python
#!/usr/bin/python
# -*- coding: utf-8 -*-

#  routers are dictionaries of URL routing parameters.
#
#  For each request, the effective router is:
#    the built-in default base router (shown below),
#    updated by the BASE router in routes.py routers,
#    updated by the app-specific router in routes.py routers (if any),
#    updated by the app-specific router from applcations/app/routes.py routers (if any)
#
#
#  Router members:
#
#  default_application: default application name
#  applications: list of all recognized applications, or 'ALL' to use all currently installed applications
#      Names in applications are always treated as an application names when they appear first in an incoming URL.
#      Set applications to None to disable the removal of application names from outgoing URLs.
#  domains: optional dict mapping domain names to application names
#      The domain name can include a port number: domain.com:8080
#      The application name can include a controller:  appx/ctlrx
#  path_prefix: a path fragment that is prefixed to all outgoing URLs and stripped from all incoming URLs
#
#  Note: default_application, applications, domains & path_prefix are permitted only in the BASE router,
#        and domain makes sense only in an application-specific router.
#        The remaining members can appear in the BASE router (as defaults for all applications)
#        or in application-specific routers.
#
#  default_controller: name of default controller
#  default_function: name of default function (all controllers)
#  controllers: list of valid controllers in selected app
#       or "DEFAULT" to use all controllers in the selected app plus 'static'
#       or None to disable controller-name removal.
#      Names in controllers are always treated as controller names when they appear in an incoming URL after
#      the (optional) application and language names. 
#  languages: list of all supported languages
#      Names in controllers are always treated as language names when they appear in an incoming URL after
#      the (optional) application name. 
#  default_language
#       The language code (for example: en, it-it) optionally appears in the URL following
#       the application (which may be omitted). For incoming URLs, the code is copied to
#       request.language; for outgoing URLs it is taken from request.language.
#       If languages=None, language support is disabled.
#       The default_language, if any, is omitted from the URL.
#  root_static: list of static files accessed from root
#       (mapped to the current application's static/ directory)
#       Each application has its own root-static files.
#  domain: the domain that maps to this application (alternative to using domains in the BASE router)
#  map_hyphen: If True (default), hyphens in incoming /a/c/f fields are converted to underscores,
#       and back to hyphens in outgoing URLs. Language, args and the query string are not affected.
#  map_static: By default, the default application is not stripped from static URLs. Set map_static=True
#       to override this policy.
#  acfe_match: regex for valid application, controller, function, extension /a/c/f.e
#  file_match: regex for valid file (used for static file names)
#  args_match: regex for valid args
#       This validation provides a measure of security. 
#       If it is changed, the application perform its own validation.
#
#
#  The built-in default router supplies default values (undefined members are None):
... (仅显示前 60 行)
```

- 判定: ok
- 备注: 路由配置示例与说明，无实现

---

## A052 · python · R1 · generated_marker

- doc_id: `python_00000_002544`
- repo_path: `schoolio/migrations/0005_auto_20190927_1423.py`
- 触发详情: `marker='Generated by'`

```python
# Generated by Django 2.2.1 on 2019-09-27 14:23

from django.db import migrations, models


class Migration(migrations.Migration):

    dependencies = [
        ('schoolio', '0004_auto_20190927_0405'),
    ]

    operations = [
        migrations.AlterField(
            model_name='student_assessment',
            name='assessment_mark',
            field=models.IntegerField(blank=True, null=True),
        ),
        migrations.AlterField(
            model_name='student_assessment',
            name='assessment_score',
            field=models.IntegerField(blank=True, null=True),
        ),
        migrations.AlterField(
            model_name='student_assessment',
            name='understanding_level',
            field=models.CharField(blank=True, max_length=150, null=True),
        ),
    ]
```

- 判定: ok
- 备注: Django 自动生成的迁移

---

## A053 · python · R2 · py_no_effective_code

- doc_id: `python_00000_004498`
- repo_path: `foodx_devops_tools/azure/__init__.py`
- 触发详情: ``

```python
#  Copyright (c) 2021 Food-X Technologies
#
#  This file is part of foodx_devops_tools.
#
#  You should have received a copy of the MIT License along with
#  foodx_devops_tools. If not, see <https://opensource.org/licenses/MIT>.

"""Azure related utilities."""
```

- 判定: ok
- 备注: 仅包文档字符串

---

## A054 · python · R2 · py_too_short

- doc_id: `python_00000_003350`
- repo_path: `publishtimer/__init__.py`
- 触发详情: `effective_lines=2`

```python
# -*- coding: utf-8 -*-
"""
Created on Mon Mar 28 15:28:24 2016

@author: <NAME>, <EMAIL>
"""

from .helpers import setup_env

done = setup_env()
```

- 判定: ok
- 备注: 两行有效代码的包初始化

---

## A055 · python · R2 · py_stub_only

- doc_id: `python_00000_002017`
- repo_path: `reco_utils/recommender/deeprec/io/iterator.py`
- 触发详情: ``

```python
# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

import numpy as np
# import tensorflow as tf
import abc


class BaseIterator(object):
    @abc.abstractmethod
    def parser_one_line(self, line):
        pass

    @abc.abstractmethod
    def load_data_from_file(self, infile):
        pass

    @abc.abstractmethod
    def _convert_data(self, labels, features):
        pass

    @abc.abstractmethod
    def gen_feed_dict(self, data_dict):
        pass


# class FFMTextIterator(BaseIterator):
#     """Data loader for FFM format based models, such as xDeepFM.
#     Iterator will not load the whole data into memory. Instead, it loads data into memory
#     per mini-batch, so that large files can be used as input data.
#     """

#     def __init__(self, hparams, graph, col_spliter=" ", ID_spliter="%"):
#         """Initialize an iterator. Create necessary placeholders for the model.
        
#         Args:
#             hparams (obj): Global hyper-parameters. Some key settings such as #_feature and #_field are there.
#             graph (obj): the running graph. All created placeholder will be added to this graph.
#             col_spliter (str): column splitter in one line.
#             ID_spliter (str): ID splitter in one line.
#         """
#         self.feature_cnt = hparams.FEATURE_COUNT
#         self.field_cnt = hparams.FIELD_COUNT
#         self.col_spliter = col_spliter
#         self.ID_spliter = ID_spliter
#         self.batch_size = hparams.batch_size

#         self.graph = graph
#         with self.graph.as_default():
#             self.labels = tf.placeholder(tf.float32, [None, 1], name="label")
#             self.fm_feat_indices = tf.placeholder(
#                 tf.int64, [None, 2], name="fm_feat_indices"
#             )
#             self.fm_feat_values = tf.placeholder(
#                 tf.float32, [None], name="fm_feat_values"
#             )
#             self.fm_feat_shape = tf.placeholder(tf.int64, [None], name="fm_feat_shape")
#             self.dnn_feat_indices = tf.placeholder(
#                 tf.int64, [None, 2], name="dnn_feat_indices"
#             )
... (仅显示前 60 行)
```

- 判定: ok
- 备注: 抽象接口桩，实现已注释

---

## A056 · python · R2 · avg_line_len

- doc_id: `python_00000_007340`
- repo_path: `pytm/__init__.py`
- 触发详情: `avg_line_len=150.0`

```python
__all__ = ['Element', 'Server', 'ExternalEntity', 'Datastore', 'Actor', 'Process', 'SetOfProcesses', 'Dataflow', 'Boundary', 'TM', 'Action', 'Lambda', 'Threat']

from .pytm import Element, Server, ExternalEntity, Dataflow, Datastore, Actor, Process, SetOfProcesses, Boundary, TM, Action, Lambda, Threat

```

- 判定: ok
- 备注: 仅 re-export 的包初始化

---

## A057 · python · R3 · size_too_small

- doc_id: `python_00000_000255`
- repo_path: `logger/__init__.py`
- 触发详情: `size=75`

```python
from .logger import Logger
from .logger_supervised import LoggerSupervised
```

- 判定: ok
- 备注: 两行 import，无实质内容

---

## A058 · python · R2 · py_too_short

- doc_id: `python_00000_006245`
- repo_path: `150-Challenges/Challenges 80 - 87/Challenge 84.py`
- 触发详情: `effective_lines=1`

```python
# 084
# Ask the user to type in their postcode.Display the first two
# letters in uppercase.

# very simple

print(input('Enter your postcode: ')[0:2].upper())
```

- 判定: ok
- 备注: 一行练习代码

---

## A059 · python · R2 · alpha_frac

- doc_id: `python_00000_003763`
- repo_path: `h2o-docs/src/booklets/v2_2015/source/Python_Vignette_code_examples/python_combine_frames_append_one_as_columns.py`
- 触发详情: `alpha=0.042`

```python
df8.cbind(df9)

#     A      B      C      D     A0    B0    C0    D0
# ----- ------ ------ ------ ------ ----- ----- -----
# -0.09  0.944  0.160  0.271 -0.351  1.66 -2.32 -0.86
# -0.95  0.669  0.664  1.535 -0.633 -1.78  0.32  1.27
#  0.17  0.657  0.970 -0.419 -1.413 -0.51  0.64 -1.25
#  0.58 -0.516 -1.598 -1.346  0.711  1.09  0.05  0.63 
#  1.04 -0.281 -0.411  0.959 -0.009 -0.47  0.41 -0.52
#  0.49  0.170  0.124 -0.170 -0.722 -0.79 -0.91 -2.09
#  1.42 -0.409 -0.525  2.155 -0.841 -0.19  0.13  0.63
#  0.94  1.192 -1.075  0.017  0.167  0.54  0.52  1.42
# -0.53  0.777 -1.090 -2.237 -0.693  0.24 -0.56  1.45
#  0.34 -0.456 -1.220 -0.456 -0.315  1.10  1.38 -0.05
# 
# [100 rows x 8 columns]
```

- 判定: ok
- 备注: 一行调用加输出注释

---

## A060 · python · R5 · dup_5gram_ratio

- doc_id: `python_00000_000284`
- repo_path: `readgadget/modules/rs_structs.py`
- 触发详情: `dup_ratio=0.421`

```python
import numpy as np
import sys

## ROCKSTAR ##
halostruct1 = np.dtype([('id',np.int64),
                        ('pos',np.float32,(6,)),
                        ('corevel',np.float32,(3,)),
                        ('bulkvel',np.float32,(3,)),
                        ('m',np.float32),
                        ('r',np.float32),
                        ('child_r',np.float32),
                        ('vmax_r',np.float32),
                        ('mgrav',np.float32),
                        ('vmax',np.float32),
                        ('rvmax',np.float32),
                        ('rs',np.float32),
                        ('klypin_rs',np.float32),
                        ('vrms',np.float32),
                        ('J',np.float32,(3,)),
                        ('energy',np.float32),
                        ('spin',np.float32),
                        ('alt_m',np.float32,(4,)),
                        ('Xoff',np.float32),
                        ('Voff',np.float32),
                        ('b_to_a',np.float32),
                        ('c_to_a',np.float32),
                        ('A',np.float32,(3,)),
                        ('b_to_a2',np.float32),
                        ('c_to_a2',np.float32),
                        ('A2',np.float32,(3,)),
                        ('bullock_spin',np.float32),
                        ('kin_to_pot',np.float32),
                        ('m_pe_b',np.float32),
                        ('m_pe_d',np.float32),
                        ('dummy1',np.float32),              ## ALIGNMENT
                        ('num_p',np.int64),
                        ('num_child_particles',np.int64),
                        ('p_start',np.int64),
                        ('desc',np.int64),
                        ('flags',np.int64),
                        ('n_core',np.int64),
                        ('dummy2',np.float32),              ## ALIGNMENT
                        ('min_pos_err',np.float32),
                        ('min_vel_err',np.float32),
                        ('min_bulkvel_err',np.float32)
                    ])

halostruct2 = np.dtype([('id',np.int64),
                        ('pos',np.float32,(6,)),
                        ('corevel',np.float32,(3,)),
                        ('bulkvel',np.float32,(3,)),
                        ('m',np.float32),
                        ('r',np.float32),
                        ('child_r',np.float32),
                        ('vmax_r',np.float32),
                        ('mgrav',np.float32),
                        ('vmax',np.float32),
                        ('rvmax',np.float32),
                        ('rs',np.float32),
                        ('klypin_rs',np.float32),
... (仅显示前 60 行)
```

- 判定: ok
- 备注: dtype 定义重复度高，信息冗余

---


> （注：部分内容由豆包 AI 生成）