import Foundation

enum RamRiskLevel {
    case safe
    case tight
    case highRisk

    var label: String {
        switch self {
        case .safe: return "3GB 內安全（iPhone 13 Pro Max 可跑）"
        case .tight: return "3–3.8GB 邊緣（需開 increased-memory-limit）"
        case .highRisk: return "> 3.8GB（建議 8GB+ iPhone / iPad 或改用預先 .bin）"
        }
    }
}

struct ComputeEstimate {
    let width: Int
    let height: Int
    let frames: Int
    let videoTokens: Int
    let audioTokens: Int
    let totalTokens: Int
    let totalTflops: Double
    let estimatedTotalSeconds: Int
    let minFreeRamGb: Double
    let textEncoderRamGb: Double
    let ditPeakRamGb: Double
    let dwdPeakRamGb: Double
    let risk: RamRiskLevel

    func formatDuration() -> String {
        let sec = max(1, estimatedTotalSeconds)
        let h = sec / 3600
        let m = (sec % 3600) / 60
        let s = sec % 60
        if h > 0 { return "\(h)h \(m)m" }
        if m > 0 { return "\(m)m \(s)s" }
        return "\(s)s"
    }

    func formatRam() -> String {
        String(format: "≥ %.2f GB RAM", minFreeRamGb)
    }
}

/// Hardware-calibrated iOS Metal + Jetsam RAM & latency estimator for pi-H3 1.5.
/// Calibrated from M5 Pro Metal & Snapdragon 8 Gen 2 measurements (320x192 -> 960x544).
enum ComputeEstimator {
    private static let numLayers = 50.0
    private static let hiddenSize = 5376.0
    private static let innerDim = 7168.0
    private static let ffnDim = 14336.0
    private static let paramsPerLayer = 385_351_680.0
    private static let fps = 24
    private static let audioTokensPerSec = 40
    private static let defaultTextTokens = 128

    static func estimate(
        mode: GenerationMode,
        megapixel: Double,
        aspectRatio: AspectRatioOption,
        durationSec: Int,
        steps: Int,
        enableAudio: BooleanLiteralType,
        settings: AppSettings
    ) -> ComputeEstimate {
        let (w, h) = aspectRatio.resolveDimensions(megapixel: megapixel)
        let actualMp = Double(w * h) / 1_000_000.0
        let frames = max(4, (durationSec * fps / 4) * 4)
        let tLat = max(1, frames / 4)
        let hTok = w / 32
        let wTok = h / 32
        let videoTokens = tLat * hTok * wTok
        let audioTokens = enableAudio ? durationSec * audioTokensPerSec : 0
        let totalTokens = videoTokens + audioTokens + defaultTextTokens

        // 1. FLOPs (TFLOPs)
        let lin = (2.0 * numLayers * paramsPerLayer * Double(totalTokens)) / 1e12
        let att = (4.0 * numLayers * Double(totalTokens) * Double(totalTokens) * innerDim) / 1e12
        let aux = 6.0 + (Double(videoTokens) / 1000.0) * 4.5 + (mode == .t2va ? 0.0 : (mode == .i2va ? 2.0 : 4.0))
        let totalTflops = Double(steps) * (lin + att) + aux

        // 2. Metal latency (calibrated from M5 Pro Metal: ~0.48s/layer INT4 @ 320x192)
        let preset = settings.activePreset
        let metalEffTflops = max(0.15, preset.peakFp16Tflops * preset.sustainedFactor * 0.38)
        let computeSec = totalTflops / metalEffTflops
        let streamSec = Double(steps) * (settings.quantMode == .int4 ? 22.0 : 42.0) + 6.0
        let estSec = Int(ceil(computeSec + streamSec))

        // 3. iOS Jetsam Peak Physical Footprint (GB)
        //    - If using precomputed .bin, text encoder RAM is 0.05 GB (keeps 6 GB iPhone 13 Pro Max well under 3.0 GB!)
        //    - Live Qwen3-VL-4B ClipProj v3.1 CPU FP32 peak is ~2.85 GB
        let usingPrecomputedBin = !settings.textBinFilename.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
        let textRamGb = usingPrecomputedBin ? 0.05 : 2.85

        let vaeRamGb = (mode == .t2va) ? 0.0 : (0.95 + 0.70 * actualMp)

        let bytesPerElem = 4.0 // Metal FP32 high-precision activations
        let gbDiv = 1024.0 * 1024.0 * 1024.0
        let residualGb = (Double(totalTokens) * hiddenSize * bytesPerElem) / gbDiv
        // Calibrated against 0.52MP (4.39 GB) & 0.98MP (7.91 GB): CPU Q/K/V/AttnOut + GPU K/V mirror
        let qkvAttnGb = (6.0 * Double(totalTokens) * innerDim * bytesPerElem) / gbDiv
        let ffnChunk = Double(min(totalTokens, max(512, settings.ffnChunkSize)))
        let ffnChunkGb = (2.0 * ffnChunk * ffnDim * bytesPerElem) / gbDiv
        let metalOverheadGb = settings.quantMode == .int4 ? 0.95 : 1.20
        let ditRamGb = settings.quantMode.layerWeightGb + residualGb + qkvAttnGb + ffnChunkGb + metalOverheadGb

        let dwdWeightGb = settings.quantMode == .int4 ? 0.31 : 0.61
        let dwdRamGb = dwdWeightGb + 0.25 + 4.3 * actualMp

        let minFreeRamGb = max(textRamGb, vaeRamGb, ditRamGb, dwdRamGb) + 0.15
        let risk: RamRiskLevel
        if minFreeRamGb <= 3.00 {
            risk = .safe
        } else if minFreeRamGb <= preset.typicalJetsamLimitGb {
            risk = .tight
        } else {
            risk = .highRisk
        }

        return ComputeEstimate(
            width: w, height: h, frames: frames,
            videoTokens: videoTokens, audioTokens: audioTokens, totalTokens: totalTokens,
            totalTflops: totalTflops, estimatedTotalSeconds: estSec,
            minFreeRamGb: minFreeRamGb, textEncoderRamGb: textRamGb,
            ditPeakRamGb: ditRamGb, dwdPeakRamGb: dwdRamGb, risk: risk
        )
    }
}
