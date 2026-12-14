package com.example.pih3video.ui

import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ExperimentalLayoutApi
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.text.KeyboardOptions
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.Button
import androidx.compose.material3.Card
import androidx.compose.material3.DropdownMenuItem
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.ExposedDropdownMenuBox
import androidx.compose.material3.ExposedDropdownMenuDefaults
import androidx.compose.material3.FilterChip
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.MenuAnchorType
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Slider
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.input.KeyboardType
import androidx.compose.ui.unit.dp
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import com.example.pih3video.data.HfModelPack
import com.example.pih3video.engine.TelaNativeEngine
import com.example.pih3video.model.BackendMode
import com.example.pih3video.model.MobileGpuPresets
import com.example.pih3video.model.QuantMode
import com.example.pih3video.model.TelaAttentionMode
import com.example.pih3video.model.TelaComputeBackend
import com.example.pih3video.model.TelaModelVariant
import com.example.pih3video.model.TelaStepCacheMode
import androidx.compose.material3.Switch
import androidx.compose.ui.Alignment
import kotlin.math.roundToInt

@OptIn(ExperimentalMaterial3Api::class, ExperimentalLayoutApi::class)
@Composable
fun SettingsScreen(
    viewModel: PiH3ViewModel,
    modifier: Modifier = Modifier
) {
    val settings by viewModel.settings.collectAsStateWithLifecycle()
    val downloadState by viewModel.downloadState.collectAsStateWithLifecycle()
    val currentPreset = MobileGpuPresets.findById(settings.selectedGpuPresetId)
    var gpuDropdownExpanded by remember { mutableStateOf(false) }
    var customTflopsText by remember(settings.customTflops) { mutableStateOf(settings.customTflops.toString()) }
    val modelStatus = remember(settings.modelDir, downloadState.completedFiles, downloadState.isDownloading) {
        viewModel.checkModelDir(settings.modelDir)
    }

    Column(
        modifier = modifier
            .fillMaxSize()
            .verticalScroll(rememberScrollState())
            .padding(horizontal = 16.dp, vertical = 12.dp),
        verticalArrangement = Arrangement.spacedBy(14.dp)
    ) {
        Text(
            text = "Tela W4A8 加速引擎與模型設定",
            style = MaterialTheme.typography.titleLarge,
            fontWeight = FontWeight.Bold
        )

        // 0. Tela-Compatible Bare-Metal Native Engine Card (ARM64 i8mm + Adreno OpenCL)
        val hwSummary = remember {
            runCatching { TelaNativeEngine.nativeHardwareSummary() }.getOrElse { "ARM64 NEON + OpenCL" }
        }
        Card {
            Column(
                modifier = Modifier
                    .fillMaxWidth()
                    .padding(14.dp),
                verticalArrangement = Arrangement.spacedBy(10.dp)
            ) {
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.SpaceBetween,
                    verticalAlignment = Alignment.CenterVertically
                ) {
                    Column(modifier = Modifier.weight(1f)) {
                        Text(
                            "Tela W4A8 原生串流引擎 (v0.3.0)",
                            style = MaterialTheme.typography.titleMedium,
                            fontWeight = FontWeight.Bold
                        )
                        Text(
                            text = hwSummary,
                            style = MaterialTheme.typography.labelSmall,
                            color = MaterialTheme.colorScheme.primary
                        )
                    }
                    Switch(
                        checked = settings.useTelaNativeEngine,
                        onCheckedChange = { v -> viewModel.updateSettings(settings.copy(useTelaNativeEngine = v)) }
                    )
                }

                if (settings.useTelaNativeEngine) {
                    Text("模型版本（2-Step / 4-Step / Ref2VA）", style = MaterialTheme.typography.labelLarge)
                    FlowRow(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                        TelaModelVariant.entries.forEach { v ->
                            FilterChip(
                                selected = settings.telaVariant == v,
                                onClick = { viewModel.updateSettings(settings.copy(telaVariant = v)) },
                                label = { Text(v.label) }
                            )
                        }
                    }

                    Text("運算後端（W4A8 GEMM + Fused SwiGLU）", style = MaterialTheme.typography.labelLarge)
                    FlowRow(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                        TelaComputeBackend.entries.forEach { b ->
                            FilterChip(
                                selected = settings.telaBackend == b,
                                onClick = { viewModel.updateSettings(settings.copy(telaBackend = b)) },
                                label = { Text(b.label) }
                            )
                        }
                    }

                    Text("Attention 加速演算法", style = MaterialTheme.typography.labelLarge)
                    FlowRow(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                        TelaAttentionMode.entries.forEach { a ->
                            FilterChip(
                                selected = settings.telaAttention == a,
                                onClick = { viewModel.updateSettings(settings.copy(telaAttention = a)) },
                                label = { Text(a.label) }
                            )
                        }
                    }

                    Text("步間快取（4-Step 專用）", style = MaterialTheme.typography.labelLarge)
                    FlowRow(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                        TelaStepCacheMode.entries.forEach { sc ->
                            FilterChip(
                                selected = settings.telaStepCache == sc,
                                onClick = { viewModel.updateSettings(settings.copy(telaStepCache = sc)) },
                                label = { Text(sc.label) }
                            )
                        }
                    }

                    Row(
                        modifier = Modifier.fillMaxWidth(),
                        horizontalArrangement = Arrangement.SpaceBetween,
                        verticalAlignment = Alignment.CenterVertically
                    ) {
                        Column(modifier = Modifier.weight(1f)) {
                            Text("CodecOPSD / PCRG 參考幀精簡", style = MaterialTheme.typography.bodyMedium, fontWeight = FontWeight.Medium)
                            Text(
                                "自動裁剪 Ref2VA / I2VA 冗餘背景 token，加速並降低記憶體",
                                style = MaterialTheme.typography.labelSmall,
                                color = MaterialTheme.colorScheme.onSurfaceVariant
                            )
                        }
                        Switch(
                            checked = settings.enableCodecOpsd,
                            onCheckedChange = { v -> viewModel.updateSettings(settings.copy(enableCodecOpsd = v)) }
                        )
                    }
                }
            }
        }

        // 1. Mobile GPU / SoC Preset & TFLOPS Configuration
        Card {
            Column(
                modifier = Modifier
                    .fillMaxWidth()
                    .padding(14.dp),
                verticalArrangement = Arrangement.spacedBy(10.dp)
            ) {
                Text("手機晶片 / GPU FP16 算力設定", style = MaterialTheme.typography.titleMedium, fontWeight = FontWeight.SemiBold)

                ExposedDropdownMenuBox(
                    expanded = gpuDropdownExpanded,
                    onExpandedChange = { gpuDropdownExpanded = it }
                ) {
                    OutlinedTextField(
                        value = "${currentPreset.chipName} (${currentPreset.gpuName}) — ${currentPreset.peakFp16Tflops} TFLOPS",
                        onValueChange = {},
                        readOnly = true,
                        label = { Text("選擇主流手機晶片預設值") },
                        trailingIcon = { ExposedDropdownMenuDefaults.TrailingIcon(expanded = gpuDropdownExpanded) },
                        modifier = Modifier
                            .fillMaxWidth()
                            .menuAnchor(MenuAnchorType.PrimaryNotEditable)
                    )
                    ExposedDropdownMenu(
                        expanded = gpuDropdownExpanded,
                        onDismissRequest = { gpuDropdownExpanded = false }
                    ) {
                        MobileGpuPresets.ALL.forEach { preset ->
                            DropdownMenuItem(
                                text = {
                                    Column {
                                        Text(preset.chipName, fontWeight = FontWeight.SemiBold)
                                        Text(
                                            "${preset.gpuName} • Peak ${preset.peakFp16Tflops} FP16 TFLOPS • UFS ${preset.ufsReadGBs} GB/s",
                                            style = MaterialTheme.typography.bodySmall,
                                            color = MaterialTheme.colorScheme.onSurfaceVariant
                                        )
                                    }
                                },
                                onClick = {
                                    gpuDropdownExpanded = false
                                    viewModel.updateSettings(
                                        settings.copy(
                                            selectedGpuPresetId = preset.id,
                                            customTflops = preset.peakFp16Tflops,
                                            sustainedEfficiency = preset.typicalSustainedFactor,
                                            ufsReadGBs = preset.ufsReadGBs
                                        )
                                    )
                                }
                            )
                        }
                    }
                }

                // Manual TFLOPS override (auto-switches to custom if edited)
                OutlinedTextField(
                    value = customTflopsText,
                    onValueChange = { txt ->
                        customTflopsText = txt
                        txt.toDoubleOrNull()?.let { parsed ->
                            viewModel.updateSettings(
                                settings.copy(
                                    selectedGpuPresetId = "custom",
                                    customTflops = parsed.coerceIn(0.1, 100.0)
                                )
                            )
                        }
                    },
                    label = { Text("手動輸入 GPU 峰值算力 (FP16 TFLOPS)") },
                    keyboardOptions = KeyboardOptions(keyboardType = KeyboardType.Decimal),
                    singleLine = true,
                    modifier = Modifier.fillMaxWidth()
                )

                Row(modifier = Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.SpaceBetween) {
                    Text("持續算力係數 (降頻/OpenCL 效率)", style = MaterialTheme.typography.bodyMedium)
                    Text(
                        "${(settings.sustainedEfficiency * 100).roundToInt()}%  (有效 ${String.format("%.2f", settings.activeEffectiveTflops)} TFLOPS)",
                        fontWeight = FontWeight.SemiBold,
                        color = MaterialTheme.colorScheme.primary
                    )
                }
                Slider(
                    value = settings.sustainedEfficiency.toFloat(),
                    onValueChange = { v -> viewModel.updateSettings(settings.copy(sustainedEfficiency = v.toDouble())) },
                    valueRange = 0.25f..0.85f
                )

                Row(modifier = Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.SpaceBetween) {
                    Text("UFS 儲存讀取速度 (分層串流 I/O)", style = MaterialTheme.typography.bodyMedium)
                    Text("${String.format("%.1f", settings.ufsReadGBs)} GB/s", fontWeight = FontWeight.SemiBold)
                }
                Slider(
                    value = settings.ufsReadGBs.toFloat(),
                    onValueChange = { v -> viewModel.updateSettings(settings.copy(ufsReadGBs = (v * 10).roundToInt() / 10.0)) },
                    valueRange = 1.0f..4.5f
                )
            }
        }

        // 2. Tela Streaming & Memory Settings
        Card {
            Column(
                modifier = Modifier
                    .fillMaxWidth()
                    .padding(14.dp),
                verticalArrangement = Arrangement.spacedBy(10.dp)
            ) {
                Text("Tela 分層串流與記憶體設定", style = MaterialTheme.typography.titleMedium, fontWeight = FontWeight.SemiBold)

                Text("權重量化精度", style = MaterialTheme.typography.labelLarge)
                FlowRow(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                    QuantMode.entries.forEach { q ->
                        FilterChip(
                            selected = settings.quantMode == q,
                            onClick = { viewModel.updateSettings(settings.copy(quantMode = q)) },
                            label = { Text(q.label) }
                        )
                    }
                }

                Text("推論後端", style = MaterialTheme.typography.labelLarge)
                FlowRow(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                    BackendMode.entries.forEach { b ->
                        FilterChip(
                            selected = settings.backendMode == b,
                            onClick = { viewModel.updateSettings(settings.copy(backendMode = b)) },
                            label = { Text(b.label) }
                        )
                    }
                }

                Text("FFN Token 分塊大小 (越小越省 RAM)", style = MaterialTheme.typography.labelLarge)
                FlowRow(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                    listOf(1024, 2048, 4096).forEach { chunk ->
                        FilterChip(
                            selected = settings.ffnChunkSize == chunk,
                            onClick = { viewModel.updateSettings(settings.copy(ffnChunkSize = chunk)) },
                            label = { Text("$chunk tokens") }
                        )
                    }
                }
            }
        }

        // 3. Model Weights Directory & Verification
        Card {
            Column(
                modifier = Modifier
                    .fillMaxWidth()
                    .padding(14.dp),
                verticalArrangement = Arrangement.spacedBy(8.dp)
            ) {
                Text("Tela Safetensors 模型權重路徑", style = MaterialTheme.typography.titleMedium, fontWeight = FontWeight.SemiBold)
                OutlinedTextField(
                    value = settings.modelDir,
                    onValueChange = { dir -> viewModel.updateSettings(settings.copy(modelDir = dir)) },
                    label = { Text("手機端模型資料夾路徑") },
                    singleLine = true,
                    modifier = Modifier.fillMaxWidth()
                )
                val statusOkColor = Color(0xFF2E7D32)
                val statusMissingColor = Color(0xFFEF6C00)
                Text(
                    text = "DiT 分層權重: ${modelStatus.ditBlocksFound}/50 層",
                    color = if (modelStatus.ditBlocksFound == 50) statusOkColor else statusMissingColor,
                    style = MaterialTheme.typography.bodySmall,
                    fontWeight = FontWeight.SemiBold
                )
                Text(
                    text = "DWD Refiner: ${if (modelStatus.hasDwdRefiner) "已就緒" else "缺少"} • " +
                        "Qwen3-VL-4B: ${if (modelStatus.hasQwenTextEncoder) "已就緒" else "缺少"}",
                    style = MaterialTheme.typography.bodySmall
                )
                Text(
                    text = "Video VAE Enc (I2VA/FL2VA): ${if (modelStatus.hasVideoVaeEncoder) "已就緒" else "缺少"} • " +
                        "Audio VAE: ${if (modelStatus.hasAudioVaeDecoder) "已就緒" else "缺少"}",
                    style = MaterialTheme.typography.bodySmall
                )

                HorizontalDivider(modifier = Modifier.padding(vertical = 4.dp))
                Text(
                    text = "從 Hugging Face 一鍵下載 Tela W4A8 模型（支援斷點續傳）",
                    style = MaterialTheme.typography.labelLarge,
                    fontWeight = FontWeight.SemiBold
                )
                Text(
                    text = "來源：sfumato-ai/MiniMax-H3-INT4 & Lakonik/pi-H3（直接讀取 .safetensors，峰值 RAM < 0.6 GB）",
                    style = MaterialTheme.typography.labelSmall,
                    color = MaterialTheme.colorScheme.onSurfaceVariant
                )

                if (downloadState.isDownloading) {
                    val overallProgress = if (downloadState.totalFiles > 0) {
                        (downloadState.completedFiles.toFloat() + downloadState.currentFilePercent / 100f) /
                            downloadState.totalFiles.toFloat()
                    } else 0f
                    LinearProgressIndicator(
                        progress = { overallProgress.coerceIn(0f, 1f) },
                        modifier = Modifier.fillMaxWidth()
                    )
                    Text(
                        text = downloadState.statusMessage,
                        style = MaterialTheme.typography.bodySmall,
                        color = MaterialTheme.colorScheme.primary
                    )
                    OutlinedButton(
                        onClick = { viewModel.cancelModelDownload() },
                        modifier = Modifier.fillMaxWidth()
                    ) {
                        Text("暫停 / 取消下載（下次自動續傳）")
                    }
                } else {
                    Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
                        Row(
                            modifier = Modifier.fillMaxWidth(),
                            horizontalArrangement = Arrangement.spacedBy(8.dp)
                        ) {
                            Button(
                                onClick = { viewModel.startModelDownload(HfModelPack.TELA_FL2VA_W4A8) },
                                modifier = Modifier.weight(1f)
                            ) {
                                Text("FL2VA T2V/I2V (11G)", style = MaterialTheme.typography.labelMedium)
                            }
                            Button(
                                onClick = { viewModel.startModelDownload(HfModelPack.PIH3_DWD_4STEP) },
                                modifier = Modifier.weight(1f)
                            ) {
                                Text("pi-H3 4-Step (3.5G)", style = MaterialTheme.typography.labelMedium)
                            }
                        }
                        Row(
                            modifier = Modifier.fillMaxWidth(),
                            horizontalArrangement = Arrangement.spacedBy(8.dp)
                        ) {
                            OutlinedButton(
                                onClick = { viewModel.startModelDownload(HfModelPack.TELA_REF2VA_4STEP) },
                                modifier = Modifier.weight(1f)
                            ) {
                                Text("Ref2VA Base (11G)", style = MaterialTheme.typography.labelMedium)
                            }
                            OutlinedButton(
                                onClick = { viewModel.startModelDownload(HfModelPack.ANYFLOW2_REF2VA_4STEP) },
                                modifier = Modifier.weight(1f)
                            ) {
                                Text("AnyFlow2 4-Step (2.6G)", style = MaterialTheme.typography.labelMedium)
                            }
                        }
                    }
                    if (downloadState.statusMessage.isNotEmpty()) {
                        Text(
                            text = downloadState.statusMessage,
                            style = MaterialTheme.typography.bodySmall,
                            color = if (downloadState.errorMessage != null) Color(0xFFC62828) else statusOkColor
                        )
                    }
                    downloadState.errorMessage?.let { err ->
                        Text(
                            text = "錯誤：$err",
                            style = MaterialTheme.typography.labelSmall,
                            color = Color(0xFFC62828)
                        )
                    }
                }
            }
        }

        Spacer(Modifier.height(16.dp))
    }
}
