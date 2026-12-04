// SPDX-License-Identifier: Apache-2.0
// Text inference for the converted Inkling 2 Loop checkpoint, ported from oMLX.

import Foundation
import MLX
import MLXLMCommon
import MLXNN

struct Inkling2Configuration: Decodable {
    struct Text: Decodable {
        struct Loop: Decodable {
            let coreStart: Int
            let coreEnd: Int
            let numPasses: Int
            let gateRank: Int
            let isVarloop: Bool?
        }

        let hiddenSize: Int
        let numHiddenLayers: Int
        let vocabSize: Int
        let unpaddedVocabSize: Int
        let numAttentionHeads: Int
        let numKeyValueHeads: Int
        let headDim: Int
        let swaNumAttentionHeads: Int
        let swaNumKeyValueHeads: Int
        let swaHeadDim: Int
        let slidingWindowSize: Int
        let dRel: Int
        let relExtent: Int
        let logScalingNFloor: Int
        let logScalingAlpha: Float
        let rmsNormEps: Float
        let qkL2ClipThreshold: Float
        let relL2ClipThreshold: Float
        let localLayerIds: [Int]?
        let layerTypes: [String]?
        let sconvKernelSize: Int
        let nLayersPerAttnResBlock: Int
        let nRoutedExperts: Int
        let numExpertsPerTok: Int
        let intermediateSize: Int
        let mlpGateSoftcap: Float
        let mlpUpSoftcap: Float
        let routeScale: Float
        let finalLogitSoftcapping: Float
        let loopConfig: Loop
        let loopNumPasses: Int?

        var core: Range<Int> { loopConfig.coreStart ..< loopConfig.coreEnd }
        var passes: Int { loopNumPasses ?? loopConfig.numPasses }

        func isSliding(_ layer: Int) -> Bool {
            if let layerTypes { return layerTypes[layer] == "hybrid_sliding" }
            return localLayerIds?.contains(layer) ?? ((layer + 1) % 6 != 0)
        }

        func validate() throws {
            let block = nLayersPerAttnResBlock
            guard block > 0, loopConfig.coreStart > 0,
                loopConfig.coreStart < loopConfig.coreEnd,
                loopConfig.coreEnd <= numHiddenLayers,
                loopConfig.coreStart.isMultiple(of: block),
                loopConfig.coreEnd.isMultiple(of: block),
                passes > 0, loopConfig.gateRank > 0, loopConfig.isVarloop != true,
                layerTypes.map({ $0.count == numHiddenLayers }) ?? true
            else {
                throw DecodingError.dataCorrupted(
                    .init(
                        codingPath: [], debugDescription: "Unsupported Inkling 2 loop configuration"
                    ))
            }
        }
    }

    let textConfig: Text
}

private typealias Text = Inkling2Configuration.Text

private func unitRMS(_ input: MLXArray) -> MLXArray {
    input * rsqrt((input * input).mean(axis: -1, keepDims: true) + 1e-6)
}

private func softcap(_ input: MLXArray, _ cap: Float) -> MLXArray {
    tanh(input / cap) * cap
}

// Each visit needs four short-convolution histories in addition to its attention cache.
private func shortConv(
    _ input: MLXArray, weight: MLXArray, state: ArraysCache?, slot: Int,
    activationType: DType, residual: MLXArray? = nil, outputType: DType = .float32
) -> MLXArray {
    let x = input.asType(activationType).asType(.float32)
    let width = weight.dim(-1)
    let length = x.dim(1)
    let past = state?[slot] ?? .zeros([x.dim(0), width - 1, x.dim(2)])
    let padded = concatenated([past, x], axis: 1)
    var result = padded[0..., 0 ..< length, 0...] * weight[0..., 0]
    for tap in 1 ..< width {
        result = result + padded[0..., tap ..< (tap + length), 0...] * weight[0..., tap]
    }
    state?[slot] = padded[0..., length..., 0...] * 1
    let convolved =
        (result.asType(weight.dtype).asType(.float32) + x)
        * (1 / Float(width + 1).squareRoot())
    let rounded = convolved.asType(activationType).asType(.float32)
    return (residual.map { $0.asType(.float32) + rounded } ?? rounded).asType(outputType)
}

private func dynamicConv(
    _ input: MLXArray, taps: MLXArray, weight: MLXArray, heads: Int,
    state: ArraysCache?, slot: Int
) -> MLXArray {
    let (batch, length, channels) = input.shape3
    let width = weight.dim(0)
    let dim = channels / heads
    let x = input.asType(.float32)
    let past = state?[slot] ?? .zeros([batch, width - 1, channels])
    let padded = concatenated([past, x], axis: 1)
    let dynamic = taps.asType(.float32).reshaped(batch, length, heads, 1, width)
    var result: MLXArray?
    for lag in 0 ..< width {
        let start = width - 1 - lag
        let rows = padded[0..., start ..< (start + length), 0...]
            .reshaped(batch, length, heads, dim)
        let tap = weight[lag].reshaped(heads, dim) + dynamic[.ellipsis, lag]
        let term = rows * tap
        result = result.map { $0 + term } ?? term
    }
    state?[slot] = padded[0..., length..., 0...] * 1
    return ((result!.reshaped(input.shape) + x) * (1 / Float(2 * width + 1).squareRoot()))
        .asType(input.dtype)
}

private final class Inkling2Query: Module {
    let query: MLXArray

    init(_ hidden: Int, _ count: Int) {
        query = .zeros([count, hidden])
    }

    func callAsFunction(_ blocks: [MLXArray], _ partial: MLXArray) -> MLXArray {
        let sources = stacked(blocks + [partial], axis: -2)
        let scores = matmul(sources, query.T) * (1 / Float(query.dim(-1)).squareRoot())
        return matmul(softmax(scores, axis: -2, precise: true).swappedAxes(-1, -2), sources)
    }
}

private final class Inkling2Experts: Module {
    @ModuleInfo var w13: SwitchLinear
    @ModuleInfo var w2: SwitchLinear

    init(_ config: Text) {
        _w13.wrappedValue = SwitchLinear(
            inputDims: config.hiddenSize, outputDims: 2 * config.intermediateSize,
            numExperts: config.nRoutedExperts, bias: false)
        _w2.wrappedValue = SwitchLinear(
            inputDims: config.intermediateSize, outputDims: config.hiddenSize,
            numExperts: config.nRoutedExperts, bias: false)
    }
}

private final class Inkling2MoE: Module {
    let experts: Inkling2Experts
    @ParameterInfo(key: "router_weight") var routerWeight: MLXArray
    @ParameterInfo(key: "router_bias") var routerBias: MLXArray
    let config: Text

    init(_ config: Text) {
        self.config = config
        experts = Inkling2Experts(config)
        _routerWeight.wrappedValue = .zeros([config.nRoutedExperts, config.hiddenSize])
        _routerBias.wrappedValue = .zeros([config.nRoutedExperts])
    }

    func callAsFunction(_ input: MLXArray) -> MLXArray {
        let x = input.reshaped(-1, config.hiddenSize)
        let scores = sigmoid(matmul(x.asType(.float32), routerWeight.T))
        let count = config.numExpertsPerTok
        let indices = argPartition(-(scores + routerBias), kth: count - 1, axis: -1)[
            0..., ..<count]
        let selected = takeAlong(scores, indices, axis: -1)
        let weights =
            selected / (selected.sum(axis: -1, keepDims: true) + 1e-20)
            * config.routeScale
        let rows = x[0..., .newAxis, .newAxis, 0...]
        let fused: MLXArray
        let output: MLXArray
        if indices.size >= 64 {
            let (sortedRows, sortedIndices, inverse) = gatherSort(x: rows, indices: indices)
            fused = experts.w13(sortedRows, sortedIndices, sortedIndices: true)
            let projected = experts.w2(activate(fused), sortedIndices, sortedIndices: true)
            output = scatterUnsort(x: projected, invOrder: inverse, shape: indices.shape)
        } else {
            fused = experts.w13(rows, indices)
            output = experts.w2(activate(fused), indices)
        }
        return weightedExpertSum(output.squeezed(axis: -2).asType(.float32), weights)
            .reshaped(input.shape)
    }

    private func activate(_ fused: MLXArray) -> MLXArray {
        let gate = fused[.ellipsis, .stride(by: 2)].asType(.float32)
        let up = fused[.ellipsis, .stride(from: 1, by: 2)].asType(.float32)
        return
            (softcap(gate, config.mlpGateSoftcap) * sigmoid(gate)
            * softcap(up, config.mlpUpSoftcap)).asType(fused.dtype)
    }
}

private final class Inkling2Attention: Module {
    @ModuleInfo(key: "in_proj") var inProj: Linear?
    @ModuleInfo(key: "q_proj") var qProj: Linear?
    @ModuleInfo(key: "k_proj") var kProj: Linear?
    @ModuleInfo(key: "v_proj") var vProj: Linear?
    @ModuleInfo(key: "o_proj") var oProj: Linear
    @ParameterInfo(key: "k_conv") var kConv: MLXArray?
    @ParameterInfo(key: "v_conv") var vConv: MLXArray?
    @ParameterInfo(key: "k_static") var kStatic: MLXArray?
    @ParameterInfo(key: "v_static") var vStatic: MLXArray?
    @ParameterInfo(key: "q_scale") var qScale: MLXArray
    @ParameterInfo(key: "r_scale") var rScale: MLXArray
    @ParameterInfo(key: "rel_proj") var relProj: MLXArray

    let config: Text
    let window: Int
    let heads: Int
    let kvHeads: Int
    let headDim: Int
    let extent: Int

    init(_ config: Text, sliding: Bool) {
        self.config = config
        window = sliding ? config.slidingWindowSize : 0
        heads = sliding ? config.swaNumAttentionHeads : config.numAttentionHeads
        kvHeads = sliding ? config.swaNumKeyValueHeads : config.numKeyValueHeads
        headDim = sliding ? config.swaHeadDim : config.headDim
        extent = sliding ? window : config.relExtent

        let dq = heads * headDim
        let dkv = kvHeads * headDim
        let qRows = 2 * dq + heads * (config.dRel + 1)
        let hidden = config.hiddenSize
        let width = config.sconvKernelSize
        if sliding {
            _inProj.wrappedValue = Linear(hidden, qRows + 2 * dkv, bias: false)
            _kConv.wrappedValue = .zeros([dkv, width])
            _vConv.wrappedValue = .zeros([dkv, width])
        } else {
            _qProj.wrappedValue = Linear(hidden, qRows, bias: false)
            _kProj.wrappedValue = Linear(hidden, dkv + kvHeads * width, bias: false)
            _vProj.wrappedValue = Linear(hidden, dkv + kvHeads * width, bias: false)
            _kStatic.wrappedValue = .zeros([width, dkv])
            _vStatic.wrappedValue = .zeros([width, dkv])
        }
        _oProj.wrappedValue = Linear(dq, hidden, bias: false)
        _qScale.wrappedValue = .ones([heads, headDim])
        _rScale.wrappedValue = .ones([heads, config.dRel])
        _relProj.wrappedValue = .zeros([config.dRel, extent])
    }

    private func rows(_ projection: Linear, _ input: MLXArray, _ range: Range<Int>) -> MLXArray {
        if let quantized = projection as? QuantizedLinear {
            return quantizedMM(
                input, quantized.weight[range], scales: quantized.scales[range],
                biases: quantized.biases?[range], groupSize: quantized.groupSize,
                bits: quantized.bits, mode: quantized.mode)
        }
        return matmul(input, projection.weight[range].T)
    }

    private func clipped(_ input: MLXArray, scale: MLXArray? = nil, limit: Float) -> MLXArray {
        let x = input.asType(.float32)
        let scaled = scale.map { x * $0 } ?? x
        let norm = sqrt((scaled * scaled).sum(axis: -1, keepDims: true))
        return (scaled * minimum(limit / (norm + 1e-6), 1)).asType(input.dtype)
    }

    func callAsFunction(
        _ xq: MLXArray, _ xk: MLXArray?, _ xv: MLXArray?, kv: KVCache?, conv: ArraysCache?
    ) -> MLXArray {
        let (batch, length, _) = xq.shape3
        let dq = heads * headDim
        let dkv = kvHeads * headDim
        let dr = heads * config.dRel
        let offset = kv?.offset ?? 0
        var q: MLXArray
        var k: MLXArray
        var v: MLXArray
        var r: MLXArray
        let gate: MLXArray
        let sink: MLXArray
        if let inProj {
            let kStart = dq
            let vStart = dq + dkv
            let tailStart = dq + 2 * dkv
            if let xk, let xv {
                q = rows(inProj, xq, 0 ..< kStart)
                k = rows(inProj, xk, kStart ..< vStart)
                v = rows(inProj, xv, vStart ..< tailStart)
                let tail = rows(inProj, xq, tailStart ..< (tailStart + dr + dq + heads))
                    .split(indices: [dr, dr + dq], axis: -1)
                (r, gate, sink) = (tail[0], tail[1], tail[2])
            } else {
                let parts = inProj(xq).split(
                    indices: [kStart, vStart, tailStart, tailStart + dr, tailStart + dr + dq],
                    axis: -1)
                (q, k, v, r, gate, sink) = (
                    parts[0], parts[1], parts[2], parts[3], parts[4], parts[5]
                )
            }
            k = shortConv(
                k, weight: kConv!, state: conv, slot: 0,
                activationType: k.dtype, outputType: k.dtype)
            v = shortConv(v, weight: vConv!, state: conv, slot: 1, activationType: v.dtype)
        } else {
            let parts = qProj!(xq).split(indices: [dq, dq + dr, 2 * dq + dr], axis: -1)
            (q, r, gate, sink) = (parts[0], parts[1], parts[2], parts[3])
            let kp = kProj!(xk!).split(indices: [dkv], axis: -1)
            let vp = vProj!(xv!).split(indices: [dkv], axis: -1)
            k = dynamicConv(
                kp[0], taps: kp[1], weight: kStatic!, heads: kvHeads, state: conv, slot: 0)
            v = dynamicConv(
                vp[0], taps: vp[1], weight: vStatic!, heads: kvHeads, state: conv, slot: 1)
        }

        q = clipped(
            q.reshaped(batch, length, heads, headDim), scale: qScale,
            limit: config.qkL2ClipThreshold)
        k = clipped(k.reshaped(batch, length, kvHeads, headDim), limit: config.qkL2ClipThreshold)
        v = unitRMS(v.asType(.float32).reshaped(batch, length, kvHeads, headDim)).asType(xq.dtype)
        r = clipped(
            r.reshaped(batch, length, heads, config.dRel), scale: rScale,
            limit: config.relL2ClipThreshold)
        if window == 0 {
            let positions = MLXArray((offset + 1) ... (offset + length)).asType(.float32)
            let scale =
                1 + config.logScalingAlpha
                * log(maximum(positions / Float(config.logScalingNFloor), 1))
            q = (q.asType(.float32) * scale.reshaped(1, length, 1, 1)).asType(q.dtype)
            r = (r.asType(.float32) * scale.reshaped(1, length, 1, 1)).asType(r.dtype)
        }

        let relative = matmul(r, relProj.asType(r.dtype)).swappedAxes(1, 2)
        q = q.swappedAxes(1, 2)
        k = k.swappedAxes(1, 2)
        v = v.swappedAxes(1, 2)
        let rotating = kv as? RotatingKVCache
        if let kv {
            (k, v) = kv.update(keys: k, values: v)
            // Single-token updates can return physical ring order.
            if length == 1, let rotating, let capacity = rotating.maxSize,
                let ordered = rotating.logicalView(tail: capacity)
            {
                (k, v) = ordered
            }
        }
        let out = attend(
            q, k, v, relative: relative, sink: sink.swappedAxes(1, 2),
            offset: offset, capacity: rotating?.maxSize,
            prefix: rotating?.preservedPrefixTokens ?? 0
        ).swappedAxes(1, 2).reshaped(batch, length, dq)
        return oProj((out.asType(.float32) * sigmoid(gate.asType(.float32))).asType(gate.dtype))
    }

    private func attend(
        _ q: MLXArray, _ k: MLXArray, _ v: MLXArray, relative: MLXArray, sink: MLXArray,
        offset: Int, capacity: Int?, prefix: Int
    ) -> MLXArray {
        let length = q.dim(2)
        let count = k.dim(2)
        let tail = capacity.map { $0 - prefix }
        let start = prefix == 0 ? tail.map { max(0, count - length - $0 + 1) } ?? 0 : 0
        let endPosition = offset + length
        let keyStart = endPosition - count
        let keyPositions: MLXArray
        if prefix > 0, keyStart > 0 {
            keyPositions = concatenated([
                MLXArray(0 ..< prefix), MLXArray((keyStart + prefix) ..< endPosition),
            ])
        } else {
            keyPositions = MLXArray((keyStart + start) ..< endPosition)
        }
        let zero = MLXArray.zeros([k.dim(0), kvHeads, 1, headDim], dtype: k.dtype)
        let keys = concatenated([zero, k[0..., 0..., start..., 0...]], axis: 2)
        let values = concatenated([zero, v[0..., 0..., start..., 0...]], axis: 2)
        // Bound the materialized additive mask even when full attention has a long prefix.
        let chunk = max(1, min(length, 4_194_304 / (q.dim(0) * heads * keys.dim(2))))
        var outputs = [MLXArray]()
        for lower in stride(from: 0, to: length, by: chunk) {
            let upper = min(length, lower + chunk)
            let queryPositions = MLXArray((offset + lower) ..< (offset + upper))
            let distance = queryPositions[0..., .newAxis] - keyPositions
            let rp = relative[0..., 0..., lower ..< upper, 0...]
            let relativeIndices = clip(distance, min: 0, max: extent - 1)
                .reshaped(1, 1, upper - lower, count - start)
            let bias = takeAlong(rp, relativeIndices, axis: -1)
            var visible = distance .>= 0
            if let tail {
                let withinTail = distance .< tail
                let retained =
                    prefix == 0 ? withinTail : logicalOr(withinTail, keyPositions .< prefix)
                visible = logicalAnd(visible, retained)
            } else if window > 0 {
                visible = logicalAnd(visible, distance .< window)
            }
            let mask = which(visible, which(distance .< extent, bias, 0), -Float.infinity)
            let sinkMask = sink[0..., 0..., lower ..< upper, .newAxis]
            let out = MLXFast.scaledDotProductAttention(
                queries: q[0..., 0..., lower ..< upper, 0...], keys: keys, values: values,
                scale: 1 / Float(headDim).squareRoot(),
                mask: concatenated([sinkMask, mask.asType(q.dtype)], axis: -1))
            if chunk < length { eval(out) }
            outputs.append(out)
        }
        return outputs.count == 1 ? outputs[0] : concatenated(outputs, axis: 2)
    }
}

private final class Inkling2Layer: Module {
    let attn: Inkling2Attention
    let mlp: Inkling2MoE
    let startsBlock: Bool
    @ModuleInfo(key: "attn_input") var attnInput: Inkling2Query?
    @ModuleInfo(key: "mlp_input") var mlpInput: Inkling2Query
    @ModuleInfo(key: "loop_message") var loopMessage: Inkling2Query?
    @ModuleInfo(key: "attn_norm") var attnNorm: RMSNorm?
    @ModuleInfo(key: "q_input_norm") var qNorm: RMSNorm?
    @ModuleInfo(key: "k_input_norm") var kNorm: RMSNorm?
    @ModuleInfo(key: "v_input_norm") var vNorm: RMSNorm?
    @ModuleInfo(key: "mlp_norm") var mlpNorm: RMSNorm
    @ParameterInfo(key: "loop_down") var loopDown: MLXArray?
    @ParameterInfo(key: "loop_gain_forget") var loopGainForget: MLXArray?
    @ParameterInfo(key: "attn_conv") var attnConv: MLXArray
    @ParameterInfo(key: "mlp_conv") var mlpConv: MLXArray

    init(_ config: Text, index: Int) {
        startsBlock = index.isMultiple(of: config.nLayersPerAttnResBlock)
        let sliding = config.isSliding(index)
        let hidden = config.hiddenSize
        let width = config.sconvKernelSize
        func norm() -> RMSNorm { RMSNorm(dimensions: hidden, eps: config.rmsNormEps) }

        attn = Inkling2Attention(config, sliding: sliding)
        mlp = Inkling2MoE(config)
        if index > 0 {
            _attnInput.wrappedValue = Inkling2Query(hidden, sliding ? 1 : 3)
        }
        _mlpInput.wrappedValue = Inkling2Query(hidden, 1)
        if config.core.contains(index) {
            let rank = config.loopConfig.gateRank
            _loopMessage.wrappedValue = Inkling2Query(hidden, 4)
            _loopDown.wrappedValue = .zeros([4, 2, hidden, rank])
            _loopGainForget.wrappedValue = .zeros([4, rank, 2 * hidden])
        }
        if sliding {
            _attnNorm.wrappedValue = norm()
        } else {
            _qNorm.wrappedValue = norm()
            _kNorm.wrappedValue = norm()
            _vNorm.wrappedValue = norm()
        }
        _mlpNorm.wrappedValue = norm()
        _attnConv.wrappedValue = .zeros([hidden, width])
        _mlpConv.wrappedValue = .zeros([hidden, width])
    }

    private func mix(_ x: MLXArray, _ messages: MLXArray, input: Int) -> MLXArray {
        let message = messages[.ellipsis, input, 0...]
        let down = loopDown![input]
        let xRounded = unitRMS(x.asType(.float32)).asType(.bfloat16).asType(.float32)
        let mRounded = unitRMS(message).asType(.bfloat16).asType(.float32)
        let low = matmul(xRounded, down[0]) + matmul(mRounded, down[1])
        let projections = matmul(
            low.asType(.bfloat16).asType(.float32), loopGainForget![input])
        let (gain, forget) = projections.split(axis: -1)
        return (1 - tanh(forget)) * x + tanh(gain) * message
    }

    func callAsFunction(
        _ hidden: MLXArray, blocks: inout [MLXArray], bank: [MLXArray],
        kv: KVCache?, conv: ArraysCache?
    ) -> MLXArray {
        let dtype = hidden.dtype
        let normalized = unitRMS(hidden.asType(.float32))
        let messages = bank.last.map { loopMessage!(Array(bank.dropLast()), $0) }
        let mixed = attnInput?(blocks, normalized)
        let qInput = mixed?[.ellipsis, 0, 0...] ?? hidden
        let q = (attnNorm ?? qNorm!)(messages.map { mix(qInput, $0, input: 0) } ?? qInput)
            .asType(dtype)

        let k: MLXArray?
        let v: MLXArray?
        if attnNorm == nil || messages != nil {
            let kInput = attnNorm == nil ? (mixed?[.ellipsis, 1, 0...] ?? hidden) : qInput
            let vInput = attnNorm == nil ? (mixed?[.ellipsis, 2, 0...] ?? hidden) : qInput
            k = (attnNorm ?? kNorm!)(messages.map { mix(kInput, $0, input: 1) } ?? kInput)
                .asType(dtype)
            v = (attnNorm ?? vNorm!)(messages.map { mix(vInput, $0, input: 2) } ?? vInput)
                .asType(dtype)
        } else {
            k = nil
            v = nil
        }
        let attention = attn(q, k, v, kv: kv, conv: conv)
        if startsBlock { blocks.append(normalized) }
        let residual = shortConv(
            attention, weight: attnConv, state: conv, slot: 2, activationType: dtype,
            residual: startsBlock ? nil : hidden)
        var y = mlpInput(blocks, unitRMS(residual))[.ellipsis, 0, 0...]
        if let messages { y = mix(y, messages, input: 3) }
        return shortConv(
            mlp(mlpNorm(y).asType(dtype)), weight: mlpConv, state: conv, slot: 3,
            activationType: dtype, residual: residual, outputType: dtype)
    }
}

private final class Inkling2Backbone: Module {
    @ModuleInfo var embed: Embedding
    @ModuleInfo(key: "embed_norm") var embedNorm: RMSNorm
    @ModuleInfo(key: "final_input") var finalInput: Inkling2Query
    let norm: RMSNorm
    let layers: [Inkling2Layer]

    init(_ config: Text) {
        let hidden = config.hiddenSize
        _embed.wrappedValue = Embedding(embeddingCount: config.vocabSize, dimensions: hidden)
        _embedNorm.wrappedValue = RMSNorm(dimensions: hidden, eps: config.rmsNormEps)
        _finalInput.wrappedValue = Inkling2Query(hidden, 1)
        norm = RMSNorm(dimensions: hidden, eps: config.rmsNormEps)
        layers = (0 ..< config.numHiddenLayers).map { Inkling2Layer(config, index: $0) }
    }
}

final class Inkling2Model: Module, LLMModel {
    let vocabularySize: Int
    private let config: Text
    private let model: Inkling2Backbone
    private let visits: [Int]
    @ModuleInfo(key: "lm_head") var lmHead: Linear

    init(_ configuration: Inkling2Configuration) throws {
        let config = configuration.textConfig
        try config.validate()
        self.config = config
        vocabularySize = config.vocabSize
        model = Inkling2Backbone(config)
        visits =
            Array(0 ..< config.core.lowerBound)
            + Array(repeating: Array(config.core), count: config.passes).flatMap { $0 }
            + Array(config.core.upperBound ..< config.numHiddenLayers)
        _lmHead.wrappedValue = Linear(config.hiddenSize, config.vocabSize, bias: false)
    }

    var excludedCheckpointNamespaces: [String] { ["vision_tower", "mtp"] }
    var loraLayers: [Module] { model.layers }
    var toolCallFormat: ToolCallFormat? { .inkling }

    var reasoningConfig: ReasoningConfig? {
        ReasoningConfig(
            startDelimiter: "<|content_thinking|>", endDelimiter: "<|end_message|>",
            promptStrategy: .none, isSpecialToken: true)
    }

    func newCache(parameters: GenerateParameters?) throws -> [any KVCache] {
        try visits.flatMap { layer -> [any KVCache] in
            let kv = try makeHybridAttentionKVCache(
                parameters: parameters, slidingWindow: config.slidingWindowSize,
                usesSlidingWindow: config.isSliding(layer))
            return [kv, ArraysCache(size: 4)]
        }
    }

    func callAsFunction(_ inputs: MLXArray, cache: [KVCache]?) -> MLXArray {
        var hidden = model.embedNorm(model.embed(inputs))
        var blocks = [MLXArray]()
        var prelude: (MLXArray, [MLXArray])?
        var bank = [MLXArray]()
        for (visit, index) in visits.enumerated() {
            if index == config.core.lowerBound {
                if let (preludeHidden, preludeBlocks) = prelude {
                    bank =
                        Array(blocks.dropFirst(preludeBlocks.count + 1))
                        + [unitRMS(hidden.asType(.float32))]
                    (hidden, blocks) = (preludeHidden, preludeBlocks)
                } else {
                    prelude = (hidden, blocks)
                }
            } else if index == config.core.upperBound {
                bank.removeAll()
            }
            hidden = model.layers[index](
                hidden, blocks: &blocks, bank: bank, kv: cache?[2 * visit],
                conv: cache?[2 * visit + 1] as? ArraysCache)
        }
        let mixed = model.finalInput(blocks, unitRMS(hidden.asType(.float32)))[.ellipsis, 0, 0...]
        let logits = lmHead(model.norm(mixed).asType(hidden.dtype)).asType(.float32)
        let valid = MLXArray(0 ..< vocabularySize) .< config.unpaddedVocabSize
        return which(valid, softcap(logits, config.finalLogitSoftcapping), -Float.infinity)
    }
}
