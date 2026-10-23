// Her hair and eyebrow cards on the Quest (docs/avatar-fidelity.md). URP, single-pass stereo.
// - Alpha to coverage under the 4x MSAA instead of a hard alpha clip: strand edges come out smooth, with no
//   sorting, and the coverage is sharpened by its screen-space slope so strands stay crisp.
// - Kajiya-Kay highlights along the strand (the cards' V direction, so the mesh bitangent): a near-white primary
//   shifted toward the tip and a warmer, wider secondary, each nudged per card so the sheen breaks up like real hair.
// - The "Strand" vertex colour from scripts/blender/build_avatar.py: R = 0 at the root to 1 at the tip (darker,
//   shadowed roots), G = a random value per card (colour and highlight variation).
// - Per strand, from the cards atlas (scripts/avatar/prepare_textures.py): R = how deep in the groom the strand sits
//   (deeper strands are shadowed by the ones over them), G = across the strand, so each one shades and catches its
//   highlight as a round strand rather than a flat card.
Shader "Silverhand/Hair Cards"
{
    Properties
    {
        [MainTexture] _BaseMap ("Strands (R depth, G across, A coverage)", 2D) = "white" {}
        _Cutoff ("Coverage cutoff", Range(0, 1)) = 0.4
        _RootColor ("Root colour", Color) = (0.05, 0.036, 0.028, 1)
        _TipColor ("Tip colour", Color) = (0.12, 0.085, 0.066, 1)
        _Variation ("Colour variation per card", Range(0, 1)) = 0.3
        _RootShade ("Light at the root", Range(0, 1)) = 0.45
        _DepthShade ("Shadow on deep strands", Range(0, 1)) = 0.35
        _StrandRound ("How round each strand shades", Range(0, 1)) = 0.5
        _Wrap ("Diffuse wrap", Range(0, 1)) = 0.5
        _SpecColor1 ("Primary highlight", Color) = (0.24, 0.23, 0.22, 1)
        _SpecExponent1 ("Primary sharpness", Float) = 180
        _SpecShift1 ("Primary shift", Range(-1, 1)) = -0.1
        _SpecColor2 ("Secondary highlight", Color) = (0.18, 0.12, 0.085, 1)
        _SpecExponent2 ("Secondary sharpness", Float) = 40
        _SpecShift2 ("Secondary shift", Range(-1, 1)) = 0.15
    }

    SubShader
    {
        Tags { "RenderType" = "TransparentCutout" "Queue" = "AlphaTest" "RenderPipeline" = "UniversalPipeline" }

        Pass
        {
            Name "ForwardLit"
            Tags { "LightMode" = "UniversalForward" }
            Cull Off
            ZWrite On
            AlphaToMask On

            HLSLPROGRAM
            #pragma vertex Vert
            #pragma fragment Frag
            #pragma multi_compile_instancing
            #include "Packages/com.unity.render-pipelines.universal/ShaderLibrary/Core.hlsl"
            #include "Packages/com.unity.render-pipelines.universal/ShaderLibrary/Lighting.hlsl"

            TEXTURE2D(_BaseMap);
            SAMPLER(sampler_BaseMap);

            CBUFFER_START(UnityPerMaterial)
                float4 _BaseMap_ST;
                half4 _RootColor, _TipColor, _SpecColor1, _SpecColor2;
                half _Cutoff, _Variation, _RootShade, _Wrap, _DepthShade, _StrandRound;
                half _SpecExponent1, _SpecShift1, _SpecExponent2, _SpecShift2;
            CBUFFER_END

            struct Attributes
            {
                float4 positionOS : POSITION;
                float3 normalOS : NORMAL;
                float4 tangentOS : TANGENT;
                float2 uv : TEXCOORD0;
                half4 color : COLOR;
                UNITY_VERTEX_INPUT_INSTANCE_ID
            };

            struct Varyings
            {
                float4 positionCS : SV_POSITION;
                float2 uv : TEXCOORD0;
                float3 positionWS : TEXCOORD1;
                half3 normalWS : TEXCOORD2;
                half3 strandWS : TEXCOORD3;
                half2 strand : TEXCOORD4;
                UNITY_VERTEX_OUTPUT_STEREO
            };

            Varyings Vert(Attributes input)
            {
                Varyings output = (Varyings)0;
                UNITY_SETUP_INSTANCE_ID(input);
                UNITY_INITIALIZE_VERTEX_OUTPUT_STEREO(output);
                VertexPositionInputs position = GetVertexPositionInputs(input.positionOS.xyz);
                VertexNormalInputs normal = GetVertexNormalInputs(input.normalOS, input.tangentOS);
                output.positionCS = position.positionCS;
                output.positionWS = position.positionWS;
                output.normalWS = normal.normalWS;
                output.strandWS = normal.bitangentWS;  // strands run along the cards' V
                output.uv = TRANSFORM_TEX(input.uv, _BaseMap);
                output.strand = input.color.rg;
                return output;
            }

            half KajiyaKay(half3 strand, half3 halfVector, half exponent)
            {
                half along = dot(strand, halfVector);
                half across = sqrt(saturate(1.0 - along * along));
                return smoothstep(-1.0, 0.0, along) * pow(across, exponent);
            }

            half4 Frag(Varyings input, bool front : SV_IsFrontFace) : SV_Target
            {
                UNITY_SETUP_STEREO_EYE_INDEX_POST_VERTEX(input);
                half4 strandData = SAMPLE_TEXTURE2D(_BaseMap, sampler_BaseMap, input.uv);
                half coverage = strandData.a;
                half alpha = saturate((coverage - _Cutoff) / max(fwidth(coverage), 0.0001) + 0.5);
                half depth = strandData.r;  // 1 = on top
                half across = strandData.g * 2.0 - 1.0;  // -1 .. 1 across the strand

                half3 normal = normalize(front ? input.normalWS : -input.normalWS);
                half3 strand = normalize(input.strandWS);
                half alongStrand = input.strand.x;
                half seed = input.strand.y - 0.5;

                Light light = GetMainLight();
                half3 toLight = light.direction;
                half3 toEye = GetWorldSpaceNormalizeViewDir(input.positionWS);
                half3 halfVector = normalize(toLight + toEye);

                half3 albedo = lerp(_RootColor.rgb, _TipColor.rgb, smoothstep(0.0, 1.0, alongStrand));
                albedo *= 1.0 + (seed + (depth - 0.5) * 0.5) * _Variation;
                half shade = lerp(_RootShade, 1.0, smoothstep(0.0, 0.35, alongStrand));  // roots sit deep in the hair
                shade *= lerp(1.0 - _DepthShade, 1.0, depth);  // strands under others are in their shadow
                // Round strands: the normal tilts across each one, so it shades and catches light like a cylinder.
                normal = normalize(normal + cross(strand, normal) * across * _StrandRound);

                half facing = dot(normal, toLight);
                half diffuse = saturate((facing + _Wrap) / (1.0 + _Wrap));
                half3 strand1 = normalize(strand + normal * (_SpecShift1 + seed * 0.12 + (depth - 0.5) * 0.1));
                half3 strand2 = normalize(strand + normal * (_SpecShift2 + seed * 0.12 + (depth - 0.5) * 0.1));
                half3 highlight = _SpecColor1.rgb * KajiyaKay(strand1, halfVector, _SpecExponent1)
                                + _SpecColor2.rgb * KajiyaKay(strand2, halfVector, _SpecExponent2);
                half3 direct = light.color * light.distanceAttenuation * (albedo * diffuse + highlight * saturate(facing * 0.5 + 0.5));
                half3 ambient = SampleSH(normal) * albedo;
                return half4((direct + ambient) * shade, alpha);
            }
            ENDHLSL
        }
    }
}
