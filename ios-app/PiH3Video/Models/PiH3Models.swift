import Foundation

enum GenerationMode: Int, CaseIterable, Codable, Identifiable {
    case t2va = 0
    case i2va = 1
    case fl2va = 2

    var id: Int { rawValue }
    var label: String {
        switch self {
        case .t2va: return "T2VA"
        case .i2va: return "I2VA"
        case .fl2va: return "FL2VA"
        }
    }
    var subtitle: String {
        switch self {
        case .t2va: return "純文字生影片 + 音訊"
        case .i2va: return "首幀圖生影片 + 音訊"
        case .fl2va: return "首尾幀生影片 + 音訊"
        }
    }
}

enum AspectRatioOption: String, CaseIterable, Codable, Identifiable {
    case landscape16_9 = "16:9"
    case portrait9_16 = "9:16"
    case square1_1 = "1:1"
    case classic4_3 = "4:3"

    var id: String { rawValue }
    var ratioW: Double {
        switch self {
        case .landscape16_9: return 16.0
        case .portrait9_16: return 9.0
        case .square1_1: return 1.0
        case .classic4_3: return 4.0
        }
    }
    var ratioH: Double {
        switch self {
        case .landscape16_9: return 9.0
        case .portrait9_16: return 16.0
        case .square1_1: return 1.0
        case .classic4_3: return 3.0
        }
    }

    func resolveDimensions(megapixel: Double) -> (Int, Int) {
        let targetPixels = max(megapixel * 1_000_000.0, 61_440.0)
        let rawH = sqrt(targetPixels * ratioH / ratioW)
        let rawW = rawH * (ratioW / ratioH)
        let w = max(8, Int((rawW / 32.0).rounded())) * 32
        let h = max(6, Int((rawH / 32.0).rounded())) * 32
        return (w, h)
    }
}

enum QuantMode: String, CaseIterable, Codable, Identifiable {
    case int4 = "INT4"
    case int8 = "INT8"

    var id: String { rawValue }
    var label: String {
        switch self {
        case .int4: return "INT4 (iPhone 推薦，單層 ~210MB)"
        case .int8: return "INT8 (iPad / 8GB+ 推薦，單層 ~400MB)"
        }
    }
    var layerWeightGb: Double { self == .int4 ? 0.21 : 0.40 }
}

struct AppleGpuPreset: Identifiable, Codable, Equatable {
    let id: String
    let chipName: String
    let deviceExample: String
    let peakFp16Tflops: Double
    let sustainedFactor: Double
    let typicalJetsamLimitGb: Double

    static let all: [AppleGpuPreset] = [
        AppleGpuPreset(id: "a15_13pm", chipName: "A15 Bionic (5-core GPU)", deviceExample: "iPhone 13 Pro Max (6 GB)", peakFp16Tflops: 3.1, sustainedFactor: 0.55, typicalJetsamLimitGb: 3.8),
        AppleGpuPreset(id: "a16_14p", chipName: "A16 Bionic (5-core GPU)", deviceExample: "iPhone 14 Pro / 15 (6 GB)", peakFp16Tflops: 3.6, sustainedFactor: 0.56, typicalJetsamLimitGb: 3.8),
        AppleGpuPreset(id: "a17_15p", chipName: "A17 Pro (6-core GPU)", deviceExample: "iPhone 15 Pro (8 GB)", peakFp16Tflops: 4.3, sustainedFactor: 0.58, typicalJetsamLimitGb: 5.5),
        AppleGpuPreset(id: "a18_16p", chipName: "A18 Pro (6-core GPU)", deviceExample: "iPhone 16 Pro (8 GB)", peakFp16Tflops: 5.1, sustainedFactor: 0.60, typicalJetsamLimitGb: 5.8),
        AppleGpuPreset(id: "m2_ipad", chipName: "Apple M2 (10-core GPU)", deviceExample: "iPad Pro M2 (8–16 GB)", peakFp16Tflops: 7.1, sustainedFactor: 0.68, typicalJetsamLimitGb: 6.5),
        AppleGpuPreset(id: "m4_ipad", chipName: "Apple M4 (10-core GPU)", deviceExample: "iPad Pro M4 (8–16 GB)", peakFp16Tflops: 9.2, sustainedFactor: 0.72, typicalJetsamLimitGb: 7.5),
    ]

    static func find(id: String) -> AppleGpuPreset {
        all.first { $0.id == id } ?? all[0]
    }
}

struct AppSettings: Codable, Equatable {
    var selectedGpuPresetId: String = "a15_13pm"
    var quantMode: QuantMode = .int4
    var useMetalBackend: Bool = true
    var ffnChunkSize: Int = 1024 // Lower chunk size saves ~110 MB on 6 GB iPhones
    var textBinFilename: String = "" // Optional precomputed .bin in PiH3_MNN/ to keep peak RAM < 2.2 GB!
    var saveToPhotos: Bool = true

    var activePreset: AppleGpuPreset { AppleGpuPreset.find(id: selectedGpuPresetId) }
}

enum TaskStatus: String, Codable {
    case queued, running, completed, failed, cancelled
}

struct VideoTask: Identifiable, Codable, Equatable {
    let id: String
    let mode: GenerationMode
    let prompt: String
    let megapixel: Double
    let aspectRatio: AspectRatioOption
    let width: Int
    let height: Int
    let durationSec: Int
    let frames: Int
    let steps: Int
    let seed: Int
    let enableAudio: Bool
    let firstFramePath: String?
    let lastFramePath: String?
    let createdAt: Date
    var startedAt: Date?
    var completedAt: Date?
    var status: TaskStatus
    var stage: String
    var progressPercent: Int
    var progressMessage: String
    var estimatedSeconds: Int
    var estimatedMinRamGb: Double
    var outputMp4Path: String?
    var errorMessage: String?
}
