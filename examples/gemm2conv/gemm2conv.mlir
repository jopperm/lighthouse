func.func @gemm2conv_nchw(%AM : memref<16x32xf32>, %BM : memref<32x64xf32>, %ResM : memref<16x64xf32>) {
    %A = bufferization.to_tensor %AM restrict : memref<16x32xf32> to tensor<16x32xf32>
    %B = bufferization.to_tensor %BM restrict : memref<32x64xf32> to tensor<32x64xf32>
    %AT_out = tensor.empty() : tensor<32x16xf32>
    %AT = linalg.transpose ins(%A : tensor<16x32xf32>) outs(%AT_out : tensor<32x16xf32>) permutation = [1, 0]
    %AT_4D = tensor.expand_shape %AT [[0, 1], [2, 3]] output_shape [1, 32, 4, 4] : tensor<32x16xf32> into tensor<1x32x4x4xf32>

    %BT_out = tensor.empty() : tensor<64x32xf32>
    %BT = linalg.transpose ins(%B : tensor<32x64xf32>) outs(%BT_out : tensor<64x32xf32>) permutation = [1, 0]
    %BT_4D = tensor.expand_shape %BT [[0], [1, 2, 3]] output_shape [64, 32, 1, 1] : tensor<64x32xf32> into tensor<64x32x1x1xf32>

    %empty = tensor.empty() : tensor<1x64x4x4xf32>
    %zero = arith.constant 0.0 : f32
    %fill = linalg.fill ins(%zero : f32) outs(%empty : tensor<1x64x4x4xf32>) -> tensor<1x64x4x4xf32>
    %Conv_4D = linalg.conv_2d_nchw_fchw ins(%AT_4D, %BT_4D : tensor<1x32x4x4xf32>, tensor<64x32x1x1xf32>) outs(%fill : tensor<1x64x4x4xf32>) -> tensor<1x64x4x4xf32>
    
    %Conv = tensor.collapse_shape %Conv_4D [[0, 1], [2, 3]] : tensor<1x64x4x4xf32> into tensor<64x16xf32>
    %ConvT_out = tensor.empty() : tensor<16x64xf32>
    %ConvT = linalg.transpose ins(%Conv : tensor<64x16xf32>) outs(%ConvT_out : tensor<16x64xf32>) permutation = [1, 0]
    
    bufferization.materialize_in_destination %ConvT in restrict writable %ResM : (tensor<16x64xf32>, memref<16x64xf32>) -> ()
    return
}

func.func @gemm2conv_nhwc(%AM : memref<16x32xf32>, %BM : memref<32x64xf32>, %ResM : memref<16x64xf32>) {
    %A = bufferization.to_tensor %AM restrict : memref<16x32xf32> to tensor<16x32xf32>
    %B = bufferization.to_tensor %BM restrict : memref<32x64xf32> to tensor<32x64xf32>
    %A_4D = tensor.expand_shape %A [[0, 1, 2], [3]] output_shape [1, 4, 4, 32] : tensor<16x32xf32> into tensor<1x4x4x32xf32>

    %BT_out = tensor.empty() : tensor<64x32xf32>
    %BT = linalg.transpose ins(%B : tensor<32x64xf32>) outs(%BT_out : tensor<64x32xf32>) permutation = [1, 0]
    %BT_4D = tensor.expand_shape %BT [[0], [1, 2, 3]] output_shape [64, 1, 1, 32] : tensor<64x32xf32> into tensor<64x1x1x32xf32>

    %empty = tensor.empty() : tensor<1x4x4x64xf32>
    %zero = arith.constant 0.0 : f32
    %fill = linalg.fill ins(%zero : f32) outs(%empty : tensor<1x4x4x64xf32>) -> tensor<1x4x4x64xf32>
    %Conv_4D = linalg.conv_2d_nhwc_fhwc ins(%A_4D, %BT_4D : tensor<1x4x4x32xf32>, tensor<64x1x1x32xf32>) outs(%fill : tensor<1x4x4x64xf32>) -> tensor<1x4x4x64xf32>
    
    %Conv = tensor.collapse_shape %Conv_4D [[0, 1, 2], [3]] : tensor<1x4x4x64xf32> into tensor<16x64xf32>
    
    bufferization.materialize_in_destination %Conv in restrict writable %ResM : (tensor<16x64xf32>, memref<16x64xf32>) -> ()
    return
}

func.func @gemm2conv_nhwc_no_transpose(%AM : memref<16x32xf32>, %BM : memref<32x64xf32>, %ResM : memref<16x64xf32>) {
    %A = bufferization.to_tensor %AM restrict : memref<16x32xf32> to tensor<16x32xf32>
    %B = bufferization.to_tensor %BM restrict : memref<32x64xf32> to tensor<32x64xf32>
    %A_4D = tensor.expand_shape %A [[0, 1, 2], [3]] output_shape [1, 1, 16, 32] : tensor<16x32xf32> into tensor<1x1x16x32xf32>
    %B_4D = tensor.expand_shape %B [[0, 1, 2], [3]] output_shape [1, 1, 32, 64] : tensor<32x64xf32> into tensor<1x1x32x64xf32>

    %empty = tensor.empty() : tensor<1x1x16x64xf32>
    %zero = arith.constant 0.0 : f32
    %fill = linalg.fill ins(%zero : f32) outs(%empty : tensor<1x1x16x64xf32>) -> tensor<1x1x16x64xf32>
    %Conv_4D = linalg.conv_2d_nhwc_hwcf ins(%A_4D, %B_4D : tensor<1x1x16x32xf32>, tensor<1x1x32x64xf32>) outs(%fill : tensor<1x1x16x64xf32>) -> tensor<1x1x16x64xf32>
    
    %Conv = tensor.collapse_shape %Conv_4D [[0, 1, 2], [3]] : tensor<1x1x16x64xf32> into tensor<16x64xf32>
    
    bufferization.materialize_in_destination %Conv in restrict writable %ResM : (tensor<16x64xf32>, memref<16x64xf32>) -> ()
    return
}

func.func @gemm(%AM : memref<16x32xf32>, %BM : memref<32x64xf32>, %ResM : memref<16x64xf32>) {
    %A = bufferization.to_tensor %AM restrict : memref<16x32xf32> to tensor<16x32xf32>
    %B = bufferization.to_tensor %BM restrict : memref<32x64xf32> to tensor<32x64xf32>
    
    %empty = tensor.empty() : tensor<16x64xf32>
    %zero = arith.constant 0.0 : f32
    %fill = linalg.fill ins(%zero : f32) outs(%empty : tensor<16x64xf32>) -> tensor<16x64xf32>
    %Res = linalg.matmul ins(%A, %B : tensor<16x32xf32>, tensor<32x64xf32>) outs(%fill : tensor<16x64xf32>) -> tensor<16x64xf32>

    bufferization.materialize_in_destination %Res in restrict writable %ResM : (tensor<16x64xf32>, memref<16x64xf32>) -> ()
    return
}
