import Combine
import Foundation

struct ModelDirStatus {
    let dirPath: String
    let exists: Bool
    let ditBlocksFound: Int
    let hasDwd: Bool
    let hasTextEncoder: Bool
    let hasVaeEncoder: Bool
    let precomputedBins: [String]
}

@MainActor
final class TaskQueueStore: ObservableObject {
    @Published var settings: AppSettings = AppSettings() {
        didSet { persistSettings() }
    }
    @Published var tasks: [VideoTask] = []
    @Published var modelStatus: ModelDirStatus
    @Published var memFootprintGb: Double = 0.0
    @Published var memAvailableGb: Double = 0.0
    @Published var deviceTotalRamGb: Double = 0.0

    private var isProcessing = false
    private let fm = FileManager.default

    var documentsDir: URL {
        fm.urls(for: .documentDirectory, in: .userDomainMask)[0]
    }
    var modelDirURL: URL {
        documentsDir.appendingPathComponent("PiH3_MNN", isDirectory: true)
    }
    var outputsDirURL: URL {
        documentsDir.appendingPathComponent("PiH3_Outputs", isDirectory: true)
    }
    private var tasksFileURL: URL { documentsDir.appendingPathComponent("pih3_tasks.json") }
    private var settingsFileURL: URL { documentsDir.appendingPathComponent("pih3_settings.json") }

    init() {
        let docs = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0]
        let mdir = docs.appendingPathComponent("PiH3_MNN", isDirectory: true)
        try? FileManager.default.createDirectory(at: mdir, withIntermediateDirectories: true)
        try? FileManager.default.createDirectory(
            at: docs.appendingPathComponent("PiH3_Outputs", isDirectory: true),
            withIntermediateDirectories: true
        )
        self.modelStatus = TaskQueueStore.scanModelDir(mdir)
        loadPersisted()
        refreshMemoryTelemetry()
    }

    func refreshModelStatus() {
        modelStatus = Self.scanModelDir(modelDirURL)
        refreshMemoryTelemetry()
    }

    func refreshMemoryTelemetry() {
        let snap = PiH3MetalBridge.currentMemorySnapshot()
        memFootprintGb = snap.physFootprintGb
        memAvailableGb = snap.availableHeadroomGb
        deviceTotalRamGb = snap.totalDeviceRamGb
    }

    func enqueue(
        mode: GenerationMode,
        prompt: String,
        megapixel: Double,
        aspectRatio: AspectRatioOption,
        durationSec: Int,
        steps: Int,
        seed: Int,
        enableAudio: Bool,
        firstFramePath: String? = nil,
        lastFramePath: String? = nil
    ) {
        let est = ComputeEstimator.estimate(
            mode: mode, megapixel: megapixel, aspectRatio: aspectRatio,
            durationSec: durationSec, steps: steps, enableAudio: enableAudio, settings: settings
        )
        let task = VideoTask(
            id: String(UUID().uuidString.prefix(8)).lowercased(),
            mode: mode,
            prompt: prompt.trimmingCharacters(in: .whitespacesAndNewlines),
            megapixel: megapixel,
            aspectRatio: aspectRatio,
            width: est.width,
            height: est.height,
            durationSec: durationSec,
            frames: est.frames,
            steps: steps,
            seed: seed,
            enableAudio: enableAudio,
            firstFramePath: firstFramePath,
            lastFramePath: lastFramePath,
            createdAt: Date(),
            startedAt: nil,
            completedAt: nil,
            status: .queued,
            stage: "queued",
            progressPercent: 0,
            progressMessage: "排隊等待執行...",
            estimatedSeconds: est.estimatedTotalSeconds,
            estimatedMinRamGb: est.minFreeRamGb,
            outputMp4Path: nil,
            errorMessage: nil
        )
        tasks.insert(task, at: 0)
        persistTasks()
        processQueueIfNeeded()
    }

    func cancelTask(_ id: String) {
        if let idx = tasks.firstIndex(where: { $0.id == id }) {
            if tasks[idx].status == .running {
                PiH3MetalBridge.shared().cancel()
            }
            tasks[idx].status = .cancelled
            tasks[idx].completedAt = Date()
            tasks[idx].progressMessage = "已取消"
            persistTasks()
        }
    }

    func deleteTask(_ id: String) {
        if let t = tasks.first(where: { $0.id == id }) {
            if t.status == .running { cancelTask(id) }
            if let mp4 = t.outputMp4Path { try? fm.removeItem(atPath: mp4) }
        }
        tasks.removeAll { $0.id == id }
        persistTasks()
    }

    private func processQueueIfNeeded() {
        guard !isProcessing else { return }
        isProcessing = true
        Task {
            defer { self.isProcessing = false }
            while let next = self.tasks.filter({ $0.status == .queued }).min(by: { $0.createdAt < $1.createdAt }) {
                await self.execute(next)
            }
        }
    }

    private func execute(_ task: VideoTask) async {
        update(task.id) {
            $0.status = .running
            $0.startedAt = Date()
            $0.stage = "init"
            $0.progressPercent = 1
            $0.progressMessage = "初始化 MNN Metal 分層引擎..."
        }
        refreshModelStatus()
        guard modelStatus.ditBlocksFound > 0 else {
            update(task.id) {
                $0.status = .failed
                $0.completedAt = Date()
                $0.progressMessage = "找不到 MNN 模型權重"
                $0.errorMessage = "請透過檔案 App 將 MNN 權重複製到「我的 iPhone / PiH3Video / PiH3_MNN」資料夾。"
            }
            return
        }

        let workDir = outputsDirURL.appendingPathComponent("tmp_\(task.id)", isDirectory: true)
        try? fm.createDirectory(at: workDir, withIntermediateDirectories: true)
        let outMp4 = outputsDirURL.appendingPathComponent("pih3_\(task.mode.label.lowercased())_\(task.id).mp4")
        let cfg = settings
        let textBinPath: String? = {
            let trimmed = cfg.textBinFilename.trimmingCharacters(in: .whitespacesAndNewlines)
            return trimmed.isEmpty ? nil : modelDirURL.appendingPathComponent(trimmed).path
        }()
        let modelPath = modelDirURL.path

        let ok: Bool = await Task.detached(priority: .userInitiated) {
            PiH3MetalBridge.shared().runPiH3(
                withModelDir: modelPath,
                backendType: cfg.useMetalBackend ? 1 : 0,
                modeOrdinal: task.mode.rawValue,
                prompt: task.prompt,
                firstFramePath: task.firstFramePath,
                lastFramePath: task.lastFramePath,
                textBinPath: textBinPath,
                outputDir: workDir.path,
                width: task.width,
                height: task.height,
                frames: task.frames,
                steps: task.steps,
                seed: task.seed,
                enableAudio: task.enableAudio,
                ffnChunkSize: cfg.ffnChunkSize
            ) { stage, _, _, _, _, pct, msg in
                Task { @MainActor in
                    self.update(task.id) {
                        $0.stage = stage
                        $0.progressPercent = min(max(Int(pct), 0), 96)
                        $0.progressMessage = msg
                    }
                    self.refreshMemoryTelemetry()
                }
            }
        }.value

        if tasks.first(where: { $0.id == task.id })?.status == .cancelled {
            try? fm.removeItem(at: workDir)
            return
        }
        guard ok else {
            try? fm.removeItem(at: workDir)
            update(task.id) {
                $0.status = .failed
                $0.completedAt = Date()
                $0.progressMessage = "MNN Metal 推論失敗或中斷"
                $0.errorMessage = "請確認模型完整與裝置剩餘記憶體（6 GB iPhone 建議用 INT4 或預先 .bin）。"
            }
            return
        }

        update(task.id) {
            $0.stage = "mux_mp4"
            $0.progressPercent = 98
            $0.progressMessage = "正在以 AVAssetWriter 封裝 H.264 MP4..."
        }
        let muxOk = await VideoMp4Muxer.muxFramesToMp4(
            framesDir: workDir, outputMp4: outMp4,
            width: task.width, height: task.height, fps: 24
        )
        try? fm.removeItem(at: workDir)

        if muxOk {
            var savedToPhotos = false
            if cfg.saveToPhotos {
                savedToPhotos = await VideoMp4Muxer.saveToPhotosLibrary(mp4URL: outMp4)
            }
            update(task.id) {
                $0.status = .completed
                $0.stage = "done"
                $0.progressPercent = 100
                $0.completedAt = Date()
                $0.outputMp4Path = outMp4.path
                $0.progressMessage = savedToPhotos ? "完成（已存為 MP4 並匯入相簿）" : "完成（已存為 MP4）"
            }
        } else {
            update(task.id) {
                $0.status = .failed
                $0.completedAt = Date()
                $0.progressMessage = "MP4 封裝失敗"
                $0.errorMessage = "AVAssetWriter 編碼失敗或找不到影格。"
            }
        }
    }

    private func update(_ id: String, _ mutate: (inout VideoTask) -> Void) {
        if let idx = tasks.firstIndex(where: { $0.id == id }) {
            mutate(&tasks[idx])
            persistTasks()
        }
    }

    private static func scanModelDir(_ dir: URL) -> ModelDirStatus {
        let fm = FileManager.default
        var isDir: ObjCBool = false
        guard fm.fileExists(atPath: dir.path, isDirectory: &isDir), isDir.boolValue else {
            return ModelDirStatus(dirPath: dir.path, exists: false, ditBlocksFound: 0, hasDwd: false, hasTextEncoder: false, hasVaeEncoder: false, precomputedBins: [])
        }
        let blocks = (0..<50).filter { i in
            let s = String(format: "%02d", i)
            return fm.fileExists(atPath: dir.appendingPathComponent("dit_block_\(s)_qkv_int4.mnn").path)
                || fm.fileExists(atPath: dir.appendingPathComponent("dit_block_\(s)_qkv_int8.mnn").path)
        }.count
        let hasDwd = fm.fileExists(atPath: dir.appendingPathComponent("dwd_refiner_int8.mnn").path)
            || fm.fileExists(atPath: dir.appendingPathComponent("dwd_refiner_int4.mnn").path)
        let hasText = fm.fileExists(atPath: dir.appendingPathComponent("qwen3_vl_4b_clipproj_v31_int4.mnn").path)
        let hasVae = fm.fileExists(atPath: dir.appendingPathComponent("video_vae_encoder.mnn").path)
            || fm.fileExists(atPath: dir.appendingPathComponent("video_vae_encoder_int4.mnn").path)
        let bins = ((try? fm.contentsOfDirectory(atPath: dir.path)) ?? [])
            .filter { $0.hasSuffix(".bin") && $0.contains("text_embeds") }
            .sorted()
        return ModelDirStatus(dirPath: dir.path, exists: true, ditBlocksFound: blocks, hasDwd: hasDwd, hasTextEncoder: hasText, hasVaeEncoder: hasVae, precomputedBins: bins)
    }

    private func persistTasks() {
        if let data = try? JSONEncoder().encode(tasks) { try? data.write(to: tasksFileURL) }
    }
    private func persistSettings() {
        if let data = try? JSONEncoder().encode(settings) { try? data.write(to: settingsFileURL) }
    }
    private func loadPersisted() {
        if let data = try? Data(contentsOf: settingsFileURL),
           let s = try? JSONDecoder().decode(AppSettings.self, from: data) {
            settings = s
        }
        if let data = try? Data(contentsOf: tasksFileURL),
           let t = try? JSONDecoder().decode([VideoTask].self, from: data) {
            tasks = t
        }
    }
}
