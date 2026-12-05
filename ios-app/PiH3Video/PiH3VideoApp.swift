import AVKit
import SwiftUI

@main
struct PiH3VideoApp: App {
    @StateObject private var store = TaskQueueStore()

    var body: some Scene {
        WindowGroup {
            TabView {
                GenerateView()
                    .tabItem { Label("生成", systemImage: "sparkles") }
                TasksView()
                    .tabItem { Label("任務", systemImage: "list.bullet.rectangle") }
                SettingsView()
                    .tabItem { Label("設定", systemImage: "slider.horizontal.3") }
            }
            .environmentObject(store)
        }
    }
}

struct GenerateView: View {
    @EnvironmentObject var store: TaskQueueStore
    @State private var mode: GenerationMode = .t2va
    @State private var prompt: String = "integrated_multimodal_description: [Shot 1] Live-action cinematic shot, a sleek red sports car driving along a sunlit coastal mountain highway at golden hour sunset."
    @State private var megapixel: Double = 0.06
    @State private var aspectRatio: AspectRatioOption = .landscape16_9
    @State private var durationSec: Int = 2
    @State private var steps: Int = 2
    @State private var seed: Int = 42
    @State private var enableAudio: Bool = true

    private var est: ComputeEstimate {
        ComputeEstimator.estimate(
            mode: mode, megapixel: megapixel, aspectRatio: aspectRatio,
            durationSec: durationSec, steps: steps, enableAudio: enableAudio,
            settings: store.settings
        )
    }

    var body: some View {
        NavigationStack {
            Form {
                Section("生成模式") {
                    Picker("模式", selection: $mode) {
                        ForEach(GenerationMode.allCases) { m in
                            Text(m.label).tag(m)
                        }
                    }
                    .pickerStyle(.segmented)
                    Text(mode.subtitle).font(.caption).foregroundStyle(.secondary)
                }

                Section("提示詞 (Prompt)") {
                    TextEditor(text: $prompt)
                        .frame(minHeight: 96)
                }

                Section("解析度與長度") {
                    VStack(alignment: .leading) {
                        Text("目標像素：\(String(format: "%.2f", megapixel)) MP（\(est.width)×\(est.height)）")
                        Slider(value: $megapixel, in: 0.06...0.50, step: 0.02)
                    }
                    Picker("比例", selection: $aspectRatio) {
                        ForEach(AspectRatioOption.allCases) { ar in
                            Text(ar.rawValue).tag(ar)
                        }
                    }
                    .pickerStyle(.segmented)
                    Stepper("長度：\(durationSec) 秒（\(est.frames) 幀 @ 24fps）", value: $durationSec, in: 1...5)
                    Picker("去噪步數", selection: $steps) {
                        Text("2-Step (pi-H3 推薦)").tag(2)
                        Text("4-Step").tag(4)
                    }
                    .pickerStyle(.segmented)
                }

                Section("預估算力與 iPhone Jetsam 記憶體上限") {
                    HStack {
                        Label(est.formatDuration(), systemImage: "clock")
                        Spacer()
                        Label(est.formatRam(), systemImage: "memorychip")
                            .foregroundStyle(est.risk == .safe ? .green : (est.risk == .tight ? .orange : .red))
                    }
                    .font(.headline)
                    Text(est.risk.label)
                        .font(.caption)
                        .foregroundStyle(.secondary)
                    Text(String(format: "裝置即時可用餘量：%.2f GB（已用 %.2f GB / 總計 %.1f GB）",
                                store.memAvailableGb, store.memFootprintGb, store.deviceTotalRamGb))
                        .font(.caption2)
                        .foregroundStyle(.secondary)
                    Button {
                        store.enqueue(
                            mode: mode, prompt: prompt, megapixel: megapixel,
                            aspectRatio: aspectRatio, durationSec: durationSec,
                            steps: steps, seed: seed, enableAudio: enableAudio
                        )
                    } label: {
                        HStack {
                            Spacer()
                            Label("送出排程（本機 Metal 生成 MP4）", systemImage: "play.fill")
                            Spacer()
                        }
                    }
                    .buttonStyle(.borderedProminent)
                    .disabled(prompt.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
                }
            }
            .navigationTitle("Pi-H3 Video (iOS)")
            .onAppear { store.refreshMemoryTelemetry() }
        }
    }
}

struct TasksView: View {
    @EnvironmentObject var store: TaskQueueStore
    @State private var playingURL: URL?

    var body: some View {
        NavigationStack {
            List {
                if store.tasks.isEmpty {
                    Text("尚無生成任務").foregroundStyle(.secondary)
                }
                ForEach(store.tasks) { task in
                    VStack(alignment: .leading, spacing: 6) {
                        HStack {
                            Text("\(task.mode.label) • \(task.width)×\(task.height) • \(task.durationSec)s")
                                .font(.headline)
                            Spacer()
                            Text(task.status.rawValue.uppercased())
                                .font(.caption2)
                                .padding(.horizontal, 6)
                                .padding(.vertical, 2)
                                .background(Color.secondary.opacity(0.15))
                                .clipShape(Capsule())
                        }
                        Text(task.prompt).lineLimit(2).font(.caption).foregroundStyle(.secondary)
                        if task.status == .running {
                            ProgressView(value: Double(task.progressPercent), total: 100.0)
                        }
                        Text(task.progressMessage).font(.caption2).foregroundStyle(.secondary)
                        if let err = task.errorMessage {
                            Text(err).font(.caption2).foregroundStyle(.red)
                        }
                        HStack {
                            if let path = task.outputMp4Path, task.status == .completed {
                                Button("播放 MP4") {
                                    playingURL = URL(fileURLWithPath: path)
                                }
                                .buttonStyle(.bordered)
                            }
                            if task.status == .running || task.status == .queued {
                                Button("取消", role: .destructive) { store.cancelTask(task.id) }
                                    .buttonStyle(.bordered)
                            }
                        }
                    }
                    .padding(.vertical, 4)
                }
                .onDelete { offsets in
                    for idx in offsets { store.deleteTask(store.tasks[idx].id) }
                }
            }
            .navigationTitle("任務佇列")
            .sheet(isPresented: Binding(get: { playingURL != nil }, set: { if !$0 { playingURL = nil } })) {
                if let url = playingURL {
                    VideoPlayer(player: AVPlayer(url: url))
                        .ignoresSafeArea()
                }
            }
        }
    }
}

struct SettingsView: View {
    @EnvironmentObject var store: TaskQueueStore

    var body: some View {
        NavigationStack {
            Form {
                Section("裝置與量化設定") {
                    Picker("Apple 晶片預設", selection: $store.settings.selectedGpuPresetId) {
                        ForEach(AppleGpuPreset.all) { p in
                            Text(p.deviceExample).tag(p.id)
                        }
                    }
                    Picker("權重量化", selection: $store.settings.quantMode) {
                        ForEach(QuantMode.allCases) { q in
                            Text(q.label).tag(q)
                        }
                    }
                    Toggle("啟用 Metal GPU 加速", isOn: $store.settings.useMetalBackend)
                    Toggle("完成後自動存至 iPhone 相簿", isOn: $store.settings.saveToPhotos)
                    Stepper("FFN 分塊大小：\(store.settings.ffnChunkSize)", value: $store.settings.ffnChunkSize, in: 512...2048, step: 256)
                }

                Section("6 GB iPhone 低記憶體模式（選用預先 .bin）") {
                    Picker("預先編碼 .bin", selection: $store.settings.textBinFilename) {
                        Text("關閉（使用本機 Qwen3-VL-4B，~2.85 GB）").tag("")
                        ForEach(store.modelStatus.precomputedBins, id: \.self) { name in
                            Text(name).tag(name)
                        }
                    }
                    Text("在 iPhone 13 Pro Max (6 GB) 若開啟預先 .bin 可把峰值壓在 2.0 GB 以內；關閉則使用本機 4B Text Encoder（需開啟 increased-memory-limit）。")
                        .font(.caption2)
                        .foregroundStyle(.secondary)
                }

                Section("模型資料夾狀態（檔案 App → PiH3Video → PiH3_MNN）") {
                    LabeledContent("DiT 分層權重", value: "\(store.modelStatus.ditBlocksFound) / 50")
                    LabeledContent("DWD Pixel Refiner", value: store.modelStatus.hasDwd ? "已就緒" : "缺少")
                    LabeledContent("Qwen3-VL-4B Text Encoder", value: store.modelStatus.hasTextEncoder ? "已就緒" : "缺少")
                    LabeledContent("Video VAE Encoder", value: store.modelStatus.hasVaeEncoder ? "已就緒" : "缺少")
                    Button("重新掃描模型資料夾") { store.refreshModelStatus() }
                }
            }
            .navigationTitle("設定")
            .onAppear { store.refreshModelStatus() }
        }
    }
}
