// Projection of the MIRAGE output in a headset (VideoProjectionSurface): unlit, transparent, with the edges of the image faded out,
// so the DR video blends into the passthrough (or black) around it instead of ending at a hard frame.
// Single-pass instanced stereo (OpenXR) is supported. Alpha accumulates as straight coverage, so a passthrough underlay shows
// through exactly where the video fades.
// With _UseMask = 1 (PassthroughPatchMask, set per renderer) the alpha is also multiplied by _MaskTex, so only the patches the DR
// changed cover the passthrough. _MaskScale maps the image UV to the mask UV.
// Stereo (VideoProjectionSurface.SetEyeView, StereoLayout): _UvRect selects the eye's part of the frame (mask and image), and a
// surface with _Eye 0 or 1 is drawn only for that eye (single-pass instanced or multiview; a single view shows the left eye's surface).
Shader "MIRAGE/FeatheredProjection"
{
    Properties
    {
        _MainTex ("Texture", 2D) = "white" {}
        _Feather ("Edge feather (fraction of the image)", Range(0, 0.25)) = 0.04
        _MaskTex ("Patch mask (PassthroughPatchMask)", 2D) = "white" {}
        [ToggleUI] _UseMask ("Show only DR patches", Float) = 0
        _MaskScale ("Image UV to mask UV", Vector) = (1, 1, 0, 0)
        _UvRect ("Part of the image shown (x, y, width, height)", Vector) = (0, 0, 1, 1)
        _Eye ("Eye that sees the surface (-1 both, 0 left, 1 right)", Float) = -1
    }
    SubShader
    {
        Tags { "Queue" = "Transparent" "RenderType" = "Transparent" "RenderPipeline" = "UniversalPipeline" "IgnoreProjector" = "True" }
        ZWrite Off
        Cull Off
        Blend SrcAlpha OneMinusSrcAlpha, One OneMinusSrcAlpha

        Pass
        {
            HLSLPROGRAM
            #pragma vertex Vert
            #pragma fragment Frag
            #pragma multi_compile_instancing
            #include "Packages/com.unity.render-pipelines.universal/ShaderLibrary/Core.hlsl"

            struct Attributes
            {
                float4 positionOS : POSITION;
                float2 uv : TEXCOORD0;
                UNITY_VERTEX_INPUT_INSTANCE_ID
            };

            struct Varyings
            {
                float4 positionCS : SV_POSITION;
                float2 uv : TEXCOORD0;
                UNITY_VERTEX_OUTPUT_STEREO
            };

            TEXTURE2D(_MainTex);
            SAMPLER(sampler_MainTex);
            TEXTURE2D(_MaskTex);
            SAMPLER(sampler_MaskTex);
            CBUFFER_START(UnityPerMaterial)
                float4 _MainTex_ST;
                float _Feather;
                float _UseMask;
                float4 _MaskScale;
                float4 _UvRect;
                float _Eye;
            CBUFFER_END

            Varyings Vert(Attributes input)
            {
                Varyings output;
                UNITY_SETUP_INSTANCE_ID(input);
                UNITY_INITIALIZE_VERTEX_OUTPUT_STEREO(output);
                output.positionCS = TransformObjectToHClip(input.positionOS.xyz);
            #if defined(UNITY_STEREO_INSTANCING_ENABLED) || defined(UNITY_STEREO_MULTIVIEW_ENABLED)
                float eyeIndex = (float)unity_StereoEyeIndex;
            #else
                float eyeIndex = 0.0; // a single view (PC window, scene view) shows the left eye's surface
            #endif
                // The other eye's surface: every vertex outside the view volume, so its triangles are clipped
                if (_Eye >= 0.0 && abs(eyeIndex - _Eye) > 0.5) output.positionCS = float4(2.0, 2.0, 2.0, 1.0);
                output.uv = TRANSFORM_TEX(input.uv, _MainTex);
                return output;
            }

            half4 Frag(Varyings input) : SV_Target
            {
                // input.uv is the position in this surface's image (edges fade there); frameUv the position in the whole frame
                float2 frameUv = input.uv * _UvRect.zw + _UvRect.xy;
                half4 color = SAMPLE_TEXTURE2D(_MainTex, sampler_MainTex, frameUv);
                float2 edge = min(input.uv, 1.0 - input.uv);
                float fade = _Feather > 0 ? smoothstep(0.0, _Feather, edge.x) * smoothstep(0.0, _Feather, edge.y) : 1.0;
                color.a *= fade;
                if (_UseMask > 0.5) color.a *= SAMPLE_TEXTURE2D(_MaskTex, sampler_MaskTex, frameUv * _MaskScale.xy).r;
                return color;
            }
            ENDHLSL
        }
    }
}
