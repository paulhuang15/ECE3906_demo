/*****************************************************************************/
/* Copyright (c) 2025 Texas Instruments Incorporated                         */
/* http://www.ti.com/                                                        */
/*                                                                           */
/*  Redistribution and  use in source  and binary forms, with  or without    */
/*  modification,  are permitted provided  that the  following conditions    */
/*  are met:                                                                 */
/*                                                                           */
/*     Redistributions  of source  code must  retain the  above copyright    */
/*     notice, this list of conditions and the following disclaimer.         */
/*                                                                           */
/*     Redistributions in binary form  must reproduce the above copyright    */
/*     notice, this  list of conditions  and the following  disclaimer in    */
/*     the  documentation  and/or   other  materials  provided  with  the    */
/*     distribution.                                                         */
/*                                                                           */
/*     Neither the  name of Texas Instruments Incorporated  nor the names    */
/*     of its  contributors may  be used to  endorse or  promote products    */
/*     derived  from   this  software  without   specific  prior  written    */
/*     permission.                                                           */
/*                                                                           */
/*  THIS SOFTWARE  IS PROVIDED BY THE COPYRIGHT  HOLDERS AND CONTRIBUTORS    */
/*  "AS IS"  AND ANY  EXPRESS OR IMPLIED  WARRANTIES, INCLUDING,  BUT NOT    */
/*  LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR    */
/*  A PARTICULAR PURPOSE ARE DISCLAIMED.  IN NO EVENT SHALL THE COPYRIGHT    */
/*  OWNER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL,    */
/*  SPECIAL,  EXEMPLARY,  OR CONSEQUENTIAL  DAMAGES  (INCLUDING, BUT  NOT    */
/*  LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE,    */
/*  DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY    */
/*  THEORY OF  LIABILITY, WHETHER IN CONTRACT, STRICT  LIABILITY, OR TORT    */
/*  (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE    */
/*  OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.     */
/*                                                                           */
/*****************************************************************************/
// tvm target: ti-npu 
#include "tvm/runtime/contrib/tvm_tinie_c28.h"
#define TVM_EXPORTS
#include "tvm/runtime/c_runtime_api.h"
#include "tvm/runtime/c_backend_api.h"
#include <math.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>

#include "soft/inc/tinie_soft.h"
#include "hard/inc/tinie.h"
extern volatile int32_t tinie_curr_layer;
extern volatile int32_t tinie_curr_sublayer;
extern volatile int32_t tinie_num_sublayers;
extern void (*tinie_sublayer_postproc)(void);
extern void tinie_sublayer_IRQHandler();
      

#include "hard/ins_asm/GCONV_iB8_oB8_kB8_iW1_iCm4_oCm8_kHiCd4evenb4_INS.h"

static const uint32_t GCONV_PARAMS[] = {
  // 8-bit weights in little-endian:
0x7f3b790e,
0xf3932f12,
0x7c742683,
0x92ca9f1,
0xcc4f2b33,
0xc32bbb81,
0xc0984466,
0x5006906,
0xf62771,
0xec262527,
0x36d6a16,
0x2c3090f5,
0xffa63da2,
0xfc09637d,
0xef2b69d6,
0xc08e8343,
0x32f60aa,
0xfc3f5705,
0x3f1ad13a,
0xcfa3e258,
0xcc219d8c,
0x90c5e83c,
0xf367f702,
0xc7b30def,
0x7c3bb92,
0xafa7215d,
0x13176e11,
0x3c0dd612,
0xf373c94c,
0xecb9957f,
0xb8f9de5f,
0xf04922a5,
0x3f5b5ede,
0xbcf51601,
0x7f49a97b,
0xcc194f9c,
0xccb0140e,
0x90c55532,
0x8fc7b034,
0xf0258574,
0x333efdf2,
0xfccf7955,
0x57a451bf,
0xccd2c98e,
0xf0a32c7b,
0xfc16e7ee,
0xec6b21d7,
0xf0919b06,
0x4a0f7e7f,
0x4e463767,
0xf02a3db8,
0x3832c25,
0xc04cb9c2,
0xc7d17d53,
0x7c4cb969,
0xd343049b,
0x475702c4,
0x53979f91,
0xff110f89,
0x4e1cb06,
0xecfa7a62,
0xffa312b9,
0x5fac1cd5,
0xccdca5da,
0x3f51bbff,
0xffee7d97,
0xff7b7c7d,
0x7e27d24f,
0x9783d23c,
0x83f786c4,
0x7e19dbcf,
0x1f3f6d48,
0x4329dd15,
0x4707a544,
0xbc8ee64a,
0x13191249,
0xbc8e74e5,
0xff2dd197,
0x7fbd13c6,
0xaca2f627,
0x3f6a9f49,
0x3f802360,
0xcc9cfb88,
0x3c5979e5,
0xd027f1eb,
0x100e1d5a,
0x788af852,
0xbdf99975,
0x43a9b81c,
0x7ca5370,
0xe323e9b9,
0x4305d350,
0xacf6fdce,
0xe8aca4dc,
0x73f16c92,
0x3c54acfa,

 // 24-bit bias in little-endian:
0xcb61,
0xff000000,
0x6e19,
0x0,
0xe5f6,
0xff000000,
0x22c7,
0x0,
0x2ecf,
0x0,
0x55ed,
0x0,
0x642b,
0x0,
0xf814,
0xff000000,
0xef8f,
0xff000000,
0xe4dc,
0xff000000,
0x5051,
0x0,
0xe5f5,
0xff000000,
0x53d8,
0x0,
0x441e,
0x0,
0xea7b,
0xff000000,
0x1ad4,
0x0,

 // (8-bit scale, 5-bit shift (store as 8-bit)) pairs in little-endian:
0x1080108,
0x1070108,
0x1090107,
0x1080108,
0x1080108,
0x1080108,
0x1080109,
0x1090108,
};

static const uint32_t GCONV_MMR[] = {
0x0,
0x0,
0x0,
0xff0000,
0x0,
0x4004011,
0x3f,
0x1,
0x1,
0x0,
0x0,
0x0,
0x28,
0x0,
0x0,
0x2,
0x0,
0x0,
0x0,
0x0,
0x0,
0x0,
0x0,
0x0,
0x0,
0x30,
0x30,
0x40,
0x40,
0x0,
0x0,
0x0,
0x0,
};
#include "hard/ins_asm/GCONV_iB8_oB8_kB8_iW1_iCm4_oCm8_kHiCd4evenb4_INS.h"

static const uint32_t GCONV_PARAMS_1[] = {
  // 8-bit weights in little-endian:
0x3a8e3e,
0xb3f78938,
0xc1e473ae,
0xc0609118,
0xfbf8fa83,
0xcf4ec98c,
0xfc384012,
0xbffaa61c,
0xf225f0e,
0xeeb2bb8e,
0xcbdf1227,
0x3409f45a,
0xa3b9ee94,
0xf0ad2578,
0xe4f421a9,
0x272bbb30,
0x3373deda,
0xfc6de160,
0xc0d501f3,
0x3fafde62,
0xff6b8176,
0x8c1,
0xff7f2eea,
0xff3f23ce,
0xfb3eb28,
0xfbfc685c,
0xe8fd89d,
0x300ff0b1,
0xf304e60d,
0xe0bd6b88,
0xf496859f,
0xf1d8c0c2,
0x35a1ad1,
0xfcecb2fd,
0x17413c1,
0xcc8ce4c6,
0x30d42fe3,
0xf0ea7f7,
0xc8c8415,
0xcc09cef8,
0xc079e8a,
0xc8dd5a28,
0xb5d15b0,
0x301a6221,
0xc30105de,
0xf1f4c3bc,
0xf19dc747,
0x301f56c6,
0x30f0edd6,
0xc3c6af39,
0x30b321f5,
0x3f32eb68,
0xd07bf2,
0x3356feae,
0xf0f0696,
0x3fef6fe0,
0x3cba9d6d,
0xcfe3fd24,
0xe1bc9eb,
0xf09a1b9c,
0xfc7d47aa,
0xf0c10abf,
0xf0ef3b84,
0xe5e2fa64,
0x3235e0d,
0x3f636f1a,
0x5000706a,
0xffeb89bc,
0x3fed153d,
0xcfcb1cff,
0x3332a70c,
0x3321eb57,
0xc0e7ad5e,
0xc83ed0ff,
0x4f44bc1e,
0xb1faecd3,
0xc058688,
0x305fe7ff,
0xc481e90b,
0xf18a7a3c,

 // 24-bit bias in little-endian:
0xe73a,
0xff000000,
0x1b90,
0x0,
0xf9e0,
0xff000000,
0xe5e9,
0xff000000,
0x79e,
0x0,
0xec22,
0xff000000,
0xe942,
0xff000000,
0xebb3,
0xff000000,

 // (8-bit scale, 5-bit shift (store as 8-bit)) pairs in little-endian:
0x1070107,
0x1070108,
0x1070107,
0x1070107,
};

static const uint32_t GCONV_MMR_1[] = {
0x0,
0x0,
0x0,
0xff0000,
0x0,
0x4004011,
0x7f,
0x0,
0x3,
0x0,
0x1,
0x1,
0x20,
0x0,
0x0,
0x2,
0x0,
0x0,
0x0,
0x0,
0x0,
0x0,
0x0,
0x100,
0x2,
0x28,
0x28,
0x30,
0x30,
0x0,
0x0,
0x0,
0x0,
};
#include "hard/ins_asm/FCONV_iB8_oB8_kB8_iW1_iC1_oHm1b2_oCm4_kHa6d4even_sH1_dupw_INS.h"

static const uint32_t FCONV_PARAMS[] = {
  // 8-bit weights in little-endian:
0x7052f6ba,
0x4c2d7173,
0x1161b0e1,
0xb7781ad8,
0x33336498,
0x3e572863,
0xcd98d238,
0x108032cc,
0x101,
0x3020100,
0x20000,
0x3010303,
0x2030103,
0x3020101,
0x3000300,
0x101,
0xc048d8e8,
0x30b4c4cc,
0x4484c084,
0xdce06860,
0xcccc9060,
0xf85ca08c,
0x346048e0,
0x4000c830,
0x1010706,
0xd080501,
0x90203,
0xe050c0f,
0x80c050e,
0xc090405,
0xf020f00,
0x20407,
0x2060a0,
0xc0d01030,
0x10100010,
0x7080a080,
0x30304080,
0xe0708030,
0xd0802080,
0x20c0,
0x7051f1b,
0x34221707,
0x1260b0e,
0x3b17313d,
0x23331639,
0x33251216,
0x3c093d03,
0x108131c,
0x808080,
0x4040c0,
0x40400040,
0xc0008000,
0xc0c00000,
0x80c000c0,
0x40008000,
0x8000,
0x1c147d6e,
0xd38b5c1c,
0x4982c38,
0xed5ec6f6,
0x8ccc59e6,
0xcf954a58,
0xf326f40e,
0x4204c73,

 // 24-bit bias in little-endian:
0xfc72,
0xff000000,
0xfcf2,
0xff000000,
0xf8fb,
0xff000000,
0x26b,
0x0,
0x147,
0x0,
0x29f,
0x0,
0xffe2,
0xff000000,
0xfc71,
0xff000000,
0xfc72,
0xff000000,
0xfcf2,
0xff000000,
0xf8fb,
0xff000000,
0x26b,
0x0,
0x147,
0x0,
0x29f,
0x0,
0xffe2,
0xff000000,
0xfc71,
0xff000000,

 // (8-bit scale, 5-bit shift (store as 8-bit)) pairs in little-endian:
0x1060106,
0x1050107,
0x1050104,
0x1060104,
0x1060106,
0x1050107,
0x1050104,
0x1060104,
};

static const uint32_t FCONV_MMR[] = {
0x0,
0x0,
0x0,
0xff0000,
0x0,
0x4004019,
0x3f,
0x1,
0x1,
0x0,
0x0,
0x0,
0x50,
0x20,
0x0,
0x10,
0x7,
0x0,
0x0,
0xfe,
0x10,
0x0,
0x0,
0x0,
0x4,
0x20,
0x20,
0x30,
0x30,
0x0,
0x0,
0x0,
0x0,
};
#include "hard/ins_asm/PADH_iB8_oB8_iCm4_INS.h"

static const uint32_t FCONV_PARAMS_sub1[] = {
  // 8-bit weights in little-endian:

 // 24-bit bias in little-endian:

 // (8-bit scale, 5-bit shift (store as 8-bit)) pairs in little-endian:
};

static const uint32_t FCONV_MMR_sub1[] = {
0x0,
0x0,
0x0,
0xff0000,
0x0,
0x4804019,
0x0,
0x0,
0x0,
0x0,
0x3,
0x3,
0x0,
0x0,
0x0,
0x0,
0x0,
0x0,
0x0,
0x0,
0x0,
0x0,
0x0,
0x104,
0x0,
0x0,
0x0,
0x0,
0x0,
0x0,
0x0,
0x0,
0x0,
};
#include "hard/ins_asm/AVGPOOL_iB8_oB8_kB2_iHiWb4even_iCm4_INS.h"

static const uint32_t AVGPOOL_PARAMS[] = {
  // 8-bit weights in little-endian:
0x40100401,
0x0,

 // 16-bit bias in little-endian:
0x200020,
0x200020,
0x200020,
0x200020,
0x200020,
0x200020,
0x200020,
0x200020,

 // (8-bit scale, 5-bit shift (store as 8-bit)) pairs in little-endian:
0x1060106,
0x1060106,
0x1060106,
0x1060106,
0x1060106,
0x1060106,
0x1060106,
0x1060106,
};

static const uint32_t AVGPOOL_MMR[] = {
0x0,
0x0,
0x0,
0xff0000,
0x0,
0x4702011,
0x3,
0x1e,
0x0,
0x0,
0x0,
0x0,
0x0,
0x0,
0x0,
0x0,
0x4,
0x0,
0x0,
0x0,
0x0,
0x0,
0x0,
0x0,
0x0,
0x1,
0x0,
0x5,
0x0,
0x0,
0x0,
0x0,
0x0,
};
#include "hard/ins_asm/MAXPOOL_iB8_iCm4_kH3_or_kW3_INS.h"

static const uint32_t MAXPOOL_PARAMS[] = {
  // 8-bit weights in little-endian:

 // 16-bit bias in little-endian:

 // (8-bit scale, 5-bit shift (store as 8-bit)) pairs in little-endian:
};

static const uint32_t MAXPOOL_MMR[] = {
0x0,
0x0,
0x0,
0xff0000,
0x0,
0x4802011,
0x3f,
0x0,
0x1,
0x0,
0x1,
0x1,
0x0,
0x0,
0x0,
0x4,
0x2,
0x0,
0x0,
0x2,
0x2,
0x0,
0x0,
0x80,
0x2,
0x0,
0x0,
0x0,
0x4,
0x0,
0x0,
0x0,
0x0,
};
extern TINIE_layer_t* tinie_sublayers;
static TINIE_layer_t __attribute__((aligned(4))) tinie_sublayers_data[2];

static uint8_t __attribute__((section(".bss.noinit.tvm"), aligned(4))) tvm_tensors[1];


static const TINIE_Dims TINIE_DIMS_0 = { .n=1, .h=1, .w=1, .c=16 };

static const TINIE_Dims TINIE_DIMS_1 = { .n=2, .h=1, .w=1, .c=16 };

static const TINIE_Dims TINIE_DIMS_2 = { .n=1, .h=1, .w=1, .c=2 };

static const TINIE_FcParams TINIE_FC_PARAMS_0 = { { -128, 127 } };


static const TINIE_LayerParams TINIE_LAYER_PARAMS_0 = { .inputSign=0, .residualSign=1, .outputSign=1, .softTinieCodegen=0, .weightBitWidth=8,  };

#ifdef __cplusplus
extern "C"
#endif
TVM_DLL int32_t tvmgen_default_ti_npu_convolveNHWC_3(int8_t* __restrict__ inputData, int8_t* __restrict__ outputData, uint8_t* __restrict__ global_const_workspace_12_var, uint8_t* __restrict__ global_workspace_13_var);
#ifdef __cplusplus
extern "C"
#endif
TVM_DLL int32_t tvmgen_default_ti_npu_convolveNHWC_1(int8_t* __restrict__ inputData, int8_t* __restrict__ outputData, uint8_t* __restrict__ global_const_workspace_8_var, uint8_t* __restrict__ global_workspace_9_var);
#ifdef __cplusplus
extern "C"
#endif
TVM_DLL int32_t tvmgen_default_ti_npu_fullyConnected_5(int8_t* __restrict__ inputData, int8_t* __restrict__ filter, int32_t* __restrict__ biasData, int8_t* __restrict__ multiplier, int8_t* __restrict__ shift, int8_t* __restrict__ outputData, uint8_t* __restrict__ global_const_workspace_18_var, uint8_t* __restrict__ global_workspace_19_var);
#ifdef __cplusplus
extern "C"
#endif
TVM_DLL int32_t tvmgen_default_ti_npu_convolveNHWC_0(int8_t* __restrict__ inputData, int8_t* __restrict__ outputData, uint8_t* __restrict__ global_const_workspace_6_var, uint8_t* __restrict__ global_workspace_7_var);
#ifdef __cplusplus
extern "C"
#endif
TVM_DLL int32_t tvmgen_default_ti_npu_avgPoolNHWC_4(int8_t* __restrict__ inputData, int8_t* __restrict__ outputData, uint8_t* __restrict__ global_const_workspace_14_var, uint8_t* __restrict__ global_workspace_15_var);
#ifdef __cplusplus
extern "C"
#endif
TVM_DLL int32_t tvmgen_default_ti_npu_maxPoolNHWC_2(int8_t* __restrict__ inputData, int8_t* __restrict__ outputData, uint8_t* __restrict__ global_const_workspace_10_var, uint8_t* __restrict__ global_workspace_11_var);
#ifdef __cplusplus
extern "C"
#endif
TVM_DLL int32_t tvmgen_default_ti_npu_convolveNHWC_3(int8_t* __restrict__ inputData, int8_t* __restrict__ outputData, uint8_t* __restrict__ global_const_workspace_12_var, uint8_t* __restrict__ global_workspace_13_var) {
  {
    tinie_sublayers_data[0] = (TINIE_layer_t) {
      sizeof(GCONV_MMR)/sizeof(GCONV_MMR[0]),
      sizeof(GCONV_PARAMS)/sizeof(GCONV_PARAMS[0]),
      sizeof(GCONV_iB8_oB8_kB8_iW1_iCm4_oCm8_kHiCd4evenb4_INS)/sizeof(GCONV_iB8_oB8_kB8_iW1_iCm4_oCm8_kHiCd4evenb4_INS[0]),
      GCONV_MMR,
      GCONV_PARAMS,
      GCONV_iB8_oB8_kB8_iW1_iCm4_oCm8_kHiCd4evenb4_INS,
      inputData,
      NULL,
      outputData,
    };
  }
  tinie_sublayers = &tinie_sublayers_data[0];
  tinie_num_sublayers = 1;
  tinie_curr_sublayer = 0;
  tinie_curr_layer += 1;
  tinie_sublayer_IRQHandler();
  return 0;
}

#ifdef __cplusplus
extern "C"
#endif
TVM_DLL int32_t tvmgen_default_ti_npu_convolveNHWC_1(int8_t* __restrict__ inputData, int8_t* __restrict__ outputData, uint8_t* __restrict__ global_const_workspace_8_var, uint8_t* __restrict__ global_workspace_9_var) {
  {
    tinie_sublayers_data[0] = (TINIE_layer_t) {
      sizeof(GCONV_MMR_1)/sizeof(GCONV_MMR_1[0]),
      sizeof(GCONV_PARAMS_1)/sizeof(GCONV_PARAMS_1[0]),
      sizeof(GCONV_iB8_oB8_kB8_iW1_iCm4_oCm8_kHiCd4evenb4_INS)/sizeof(GCONV_iB8_oB8_kB8_iW1_iCm4_oCm8_kHiCd4evenb4_INS[0]),
      GCONV_MMR_1,
      GCONV_PARAMS_1,
      GCONV_iB8_oB8_kB8_iW1_iCm4_oCm8_kHiCd4evenb4_INS,
      inputData,
      NULL,
      outputData,
    };
  }
  tinie_sublayers = &tinie_sublayers_data[0];
  tinie_num_sublayers = 1;
  tinie_curr_sublayer = 0;
  tinie_curr_layer += 1;
  tinie_sublayer_IRQHandler();
  return 0;
}

#ifdef __cplusplus
extern "C"
#endif
TVM_DLL int32_t tvmgen_default_ti_npu_fullyConnected_5(int8_t* __restrict__ inputData, int8_t* __restrict__ filter, int32_t* __restrict__ biasData, int8_t* __restrict__ multiplier, int8_t* __restrict__ shift, int8_t* __restrict__ outputData, uint8_t* __restrict__ global_const_workspace_18_var, uint8_t* __restrict__ global_workspace_19_var) {
  const TINIE_PerChannelQuantParams quantParams = { (uint8_t*)multiplier, (uint8_t*)shift };
  TINIE_Status status = TINIE_fullyConnected(&TINIE_FC_PARAMS_0, &quantParams, &TINIE_DIMS_0, inputData, &TINIE_LAYER_PARAMS_0, &TINIE_DIMS_1, filter, biasData, &TINIE_DIMS_2, outputData);
  if (status != TINIE_SUCCESS) {
    return -1;
  }
  return 0;
}

#ifdef __cplusplus
extern "C"
#endif
TVM_DLL int32_t tvmgen_default_ti_npu_convolveNHWC_0(int8_t* __restrict__ inputData, int8_t* __restrict__ outputData, uint8_t* __restrict__ global_const_workspace_6_var, uint8_t* __restrict__ global_workspace_7_var) {
  {
    tinie_sublayers_data[0] = (TINIE_layer_t) {
      sizeof(FCONV_MMR)/sizeof(FCONV_MMR[0]),
      sizeof(FCONV_PARAMS)/sizeof(FCONV_PARAMS[0]),
      sizeof(FCONV_iB8_oB8_kB8_iW1_iC1_oHm1b2_oCm4_kHa6d4even_sH1_dupw_INS)/sizeof(FCONV_iB8_oB8_kB8_iW1_iC1_oHm1b2_oCm4_kHa6d4even_sH1_dupw_INS[0]),
      FCONV_MMR,
      FCONV_PARAMS,
      FCONV_iB8_oB8_kB8_iW1_iC1_oHm1b2_oCm4_kHa6d4even_sH1_dupw_INS,
      inputData,
      NULL,
      outputData,
    };
  }
  {
    tinie_sublayers_data[1] = (TINIE_layer_t) {
      sizeof(FCONV_MMR_sub1)/sizeof(FCONV_MMR_sub1[0]),
      sizeof(FCONV_PARAMS_sub1)/sizeof(FCONV_PARAMS_sub1[0]),
      sizeof(PADH_iB8_oB8_iCm4_INS)/sizeof(PADH_iB8_oB8_iCm4_INS[0]),
      FCONV_MMR_sub1,
      FCONV_PARAMS_sub1,
      PADH_iB8_oB8_iCm4_INS,
      inputData,
      NULL,
      outputData,
    };
  }
  tinie_sublayers = &tinie_sublayers_data[0];
  tinie_num_sublayers = 2;
  tinie_curr_sublayer = 0;
  tinie_curr_layer += 1;
  tinie_sublayer_IRQHandler();
  return 0;
}

#ifdef __cplusplus
extern "C"
#endif
TVM_DLL int32_t tvmgen_default_ti_npu_avgPoolNHWC_4(int8_t* __restrict__ inputData, int8_t* __restrict__ outputData, uint8_t* __restrict__ global_const_workspace_14_var, uint8_t* __restrict__ global_workspace_15_var) {
  {
    tinie_sublayers_data[0] = (TINIE_layer_t) {
      sizeof(AVGPOOL_MMR)/sizeof(AVGPOOL_MMR[0]),
      sizeof(AVGPOOL_PARAMS)/sizeof(AVGPOOL_PARAMS[0]),
      sizeof(AVGPOOL_iB8_oB8_kB2_iHiWb4even_iCm4_INS)/sizeof(AVGPOOL_iB8_oB8_kB2_iHiWb4even_iCm4_INS[0]),
      AVGPOOL_MMR,
      AVGPOOL_PARAMS,
      AVGPOOL_iB8_oB8_kB2_iHiWb4even_iCm4_INS,
      inputData,
      NULL,
      outputData,
    };
  }
  tinie_sublayers = &tinie_sublayers_data[0];
  tinie_num_sublayers = 1;
  tinie_curr_sublayer = 0;
  tinie_curr_layer += 1;
  tinie_sublayer_IRQHandler();
  return 0;
}

#ifdef __cplusplus
extern "C"
#endif
TVM_DLL int32_t tvmgen_default_ti_npu_maxPoolNHWC_2(int8_t* __restrict__ inputData, int8_t* __restrict__ outputData, uint8_t* __restrict__ global_const_workspace_10_var, uint8_t* __restrict__ global_workspace_11_var) {
  {
    tinie_sublayers_data[0] = (TINIE_layer_t) {
      sizeof(MAXPOOL_MMR)/sizeof(MAXPOOL_MMR[0]),
      sizeof(MAXPOOL_PARAMS)/sizeof(MAXPOOL_PARAMS[0]),
      sizeof(MAXPOOL_iB8_iCm4_kH3_or_kW3_INS)/sizeof(MAXPOOL_iB8_iCm4_kH3_or_kW3_INS[0]),
      MAXPOOL_MMR,
      MAXPOOL_PARAMS,
      MAXPOOL_iB8_iCm4_kH3_or_kW3_INS,
      inputData,
      NULL,
      outputData,
    };
  }
  tinie_sublayers = &tinie_sublayers_data[0];
  tinie_num_sublayers = 1;
  tinie_curr_sublayer = 0;
  tinie_curr_layer += 1;
  tinie_sublayer_IRQHandler();
  return 0;
}

