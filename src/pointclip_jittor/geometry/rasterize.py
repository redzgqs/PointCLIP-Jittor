"""PointCLIP inverse-depth rasterization for camera-space point clouds."""
import jittor as jt


RESOLUTION = 128


def _eager_cuda_pixels(camera, resolution):
    """Match each float32 operation of upstream points2depth before ceil."""
    return jt.code([camera.shape[0], camera.shape[1], 2], "int32", [camera], cuda_src=f"""
        __global__ static void pixel_indices(@ARGS_DEF) {{
            @PRECALC
            int view = blockIdx.y;
            int point = blockIdx.x * blockDim.x + threadIdx.x;
            if (point >= in0_shape1) return;
            float z = __fadd_rn(@in0(view,point,2), 1e-12f);
            for (int axis = 0; axis < 2; ++axis) {{
                float ratio = __fdiv_rn(@in0(view,point,axis), z);
                float shifted = __fadd_rn(ratio, 1.0f);
                float scaled = __fmul_rn(shifted, {int(resolution)}.0f);
                float coord = __fmul_rn(scaled, 0.5f);
                @out(view,point,axis) = __float2int_ru(__fadd_rn(coord, -0.5f));
            }}
        }}
        pixel_indices<<<dim3((in0_shape1+127)/128, in0_shape0),128>>>(@ARGS);
    """)


def project_camera_points(camera, resolution=RESOLUTION, *, eager_pixel_rounding=False):
    """Rasterize one image per camera-coordinate point cloud [K, N, 3]."""
    z = camera[:, :, 2]
    # The author uses X for image rows and Y for columns. The 1x1 footprint
    # samples ceil(coord - 0.5), including the half-pixel tie convention.
    if eager_pixel_rounding and jt.flags.use_cuda:
        # PointCLIP uses eager PyTorch ops. A fused quotient or sum can change
        # the side of a half-pixel boundary even with identical camera points.
        coords = _eager_cuda_pixels(camera, resolution)
        row, col = coords[:, :, 0], coords[:, :, 1]
    else:
        row = jt.ceil((camera[:, :, 0] / (z + 1e-12) + 1) * (resolution / 2) - 0.5).int32()
        col = jt.ceil((camera[:, :, 1] / (z + 1e-12) + 1) * (resolution / 2) - 0.5).int32()
    valid = (z >= 0) & (row >= 0) & (row < resolution) & (col >= 0) & (col < resolution)
    pixels = jt.where(valid, row * resolution + col, 0).int32()
    weights = jt.where(valid, 1 / (z + 1e-12), 0.0)

    def pixel_sum(values):
        # Source [view, point] contributes to destination [view, pixel_id].
        return values.reindex_reduce("add", [camera.shape[0], resolution**2],
                                     ["i0", "@e0(i0,i1)"], extras=[pixels])

    sum_weights = pixel_sum(weights)
    sum_depths = pixel_sum(z * weights)
    depth = sum_depths / jt.where(sum_weights == 0, 1.0, sum_weights)
    return depth.reshape(-1, resolution, resolution)
