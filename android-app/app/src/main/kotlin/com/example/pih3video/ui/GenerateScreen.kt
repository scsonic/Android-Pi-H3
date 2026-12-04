package com.example.pih3video.ui

import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.PickVisualMediaRequest
import androidx.activity.result.contract.ActivityResultContracts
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
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.text.KeyboardOptions
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.Image
import androidx.compose.material.icons.filled.Memory
import androidx.compose.material.icons.filled.PlayArrow
import androidx.compose.material.icons.filled.Schedule
import androidx.compose.material3.Button
import androidx.compose.material3.Card
import androidx.compose.material3.CardDefaults
import androidx.compose.material3.FilterChip
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.Icon
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.SegmentedButton
import androidx.compose.material3.SegmentedButtonDefaults
import androidx.compose.material3.SingleChoiceSegmentedButtonRow
import androidx.compose.material3.Slider
import androidx.compose.material3.Surface
import androidx.compose.material3.Switch
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.input.KeyboardType
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import com.example.pih3video.estimator.RamRiskLevel
import com.example.pih3video.model.AspectRatioOption
import com.example.pih3video.model.GenerationMode
import java.io.File
import kotlin.math.roundToInt

@OptIn(ExperimentalLayoutApi::class)
@Composable
fun GenerateScreen(
    viewModel: PiH3ViewModel,
    onTaskSubmitted: () -> Unit,
    modifier: Modifier = Modifier
) {
    val form by viewModel.form.collectAsStateWithLifecycle()
    val settings by viewModel.settings.collectAsStateWithLifecycle()
    val estimate = viewModel.currentEstimate(form, settings)

    val pickFirstFrame = rememberLauncherForActivityResult(
        contract = ActivityResultContracts.PickVisualMedia()
    ) { uri ->
        if (uri != null) {
            val cached = viewModel.importImageUriToCache(uri, "first")
            viewModel.updateForm { it.copy(firstFramePath = cached) }
        }
    }

    val pickLastFrame = rememberLauncherForActivityResult(
        contract = ActivityResultContracts.PickVisualMedia()
    ) { uri ->
        if (uri != null) {
            val cached = viewModel.importImageUriToCache(uri, "last")
            viewModel.updateForm { it.copy(lastFramePath = cached) }
        }
    }

    Column(modifier = modifier.fillMaxSize()) {
        Column(
            modifier = Modifier
                .weight(1f)
                .verticalScroll(rememberScrollState())
                .padding(horizontal = 16.dp, vertical = 12.dp),
            verticalArrangement = Arrangement.spacedBy(14.dp)
        ) {
            Text(
                text = "Pi-H3 2-Step 生成參數",
                style = MaterialTheme.typography.titleLarge,
                fontWeight = FontWeight.Bold
            )

            // 1. Mode selector: T2VA / I2VA / FL2VA
            SingleChoiceSegmentedButtonRow(modifier = Modifier.fillMaxWidth()) {
                GenerationMode.entries.forEachIndexed { idx, mode ->
                    SegmentedButton(
                        selected = form.mode == mode,
                        onClick = { viewModel.updateForm { it.copy(mode = mode) } },
                        shape = SegmentedButtonDefaults.itemShape(idx, GenerationMode.entries.size)
                    ) {
                        Text(mode.label, maxLines = 1)
                    }
                }
            }
            Text(
                text = form.mode.description,
                style = MaterialTheme.typography.bodySmall,
                color = MaterialTheme.colorScheme.onSurfaceVariant
            )

            // 2. Prompt
            OutlinedTextField(
                value = form.prompt,
                onValueChange = { txt -> viewModel.updateForm { it.copy(prompt = txt) } },
                label = { Text("提示詞 (Prompt)") },
                minLines = 3,
                maxLines = 5,
                modifier = Modifier.fillMaxWidth()
            )

            // 3. First / Last Frame Pickers for I2VA & FL2VA
            if (form.mode == GenerationMode.I2VA || form.mode == GenerationMode.FL2VA) {
                Card(
                    colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.surfaceVariant.copy(alpha = 0.5f))
                ) {
                    Column(
                        modifier = Modifier
                            .fillMaxWidth()
                            .padding(12.dp),
                        verticalArrangement = Arrangement.spacedBy(8.dp)
                    ) {
                        Text("輸入關鍵影格 (Image / First-Last Frame)", style = MaterialTheme.typography.labelLarge)
                        Row(
                            modifier = Modifier.fillMaxWidth(),
                            horizontalArrangement = Arrangement.spacedBy(8.dp)
                        ) {
                            OutlinedButton(
                                onClick = {
                                    pickFirstFrame.launch(
                                        PickVisualMediaRequest(ActivityResultContracts.PickVisualMedia.ImageOnly)
                                    )
                                },
                                modifier = Modifier.weight(1f)
                            ) {
                                Icon(Icons.Default.Image, contentDescription = null, modifier = Modifier.size(18.dp))
                                Spacer(Modifier.width(6.dp))
                                Text(
                                    text = form.firstFramePath?.let { "首幀: ${File(it).name}" } ?: "選擇首幀 (First)",
                                    maxLines = 1,
                                    overflow = TextOverflow.Ellipsis
                                )
                            }
                            if (form.mode == GenerationMode.FL2VA) {
                                OutlinedButton(
                                    onClick = {
                                        pickLastFrame.launch(
                                            PickVisualMediaRequest(ActivityResultContracts.PickVisualMedia.ImageOnly)
                                        )
                                    },
                                    modifier = Modifier.weight(1f)
                                ) {
                                    Icon(Icons.Default.Image, contentDescription = null, modifier = Modifier.size(18.dp))
                                    Spacer(Modifier.width(6.dp))
                                    Text(
                                        text = form.lastFramePath?.let { "尾幀: ${File(it).name}" } ?: "選擇尾幀 (Last)",
                                        maxLines = 1,
                                        overflow = TextOverflow.Ellipsis
                                    )
                                }
                            }
                        }
                    }
                }
            }

            // 4. Megapixel & Aspect Ratio
            Card {
                Column(
                    modifier = Modifier
                        .fillMaxWidth()
                        .padding(12.dp),
                    verticalArrangement = Arrangement.spacedBy(8.dp)
                ) {
                    Row(
                        modifier = Modifier.fillMaxWidth(),
                        horizontalArrangement = Arrangement.SpaceBetween,
                        verticalAlignment = Alignment.CenterVertically
                    ) {
                        Text("解析度 (Megapixel)", style = MaterialTheme.typography.labelLarge)
                        Text(
                            text = String.format("%.2f MP  (%d × %d)", form.megapixel, estimate.width, estimate.height),
                            style = MaterialTheme.typography.bodyMedium,
                            fontWeight = FontWeight.SemiBold,
                            color = MaterialTheme.colorScheme.primary
                        )
                    }
                    Slider(
                        value = form.megapixel.toFloat(),
                        onValueChange = { v ->
                            val snapped = (v * 20f).roundToInt() / 20.0
                            viewModel.updateForm { it.copy(megapixel = snapped) }
                        },
                        valueRange = 0.15f..0.75f
                    )
                    FlowRow(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                        listOf(0.15, 0.25, 0.50, 0.75).forEach { mp ->
                            FilterChip(
                                selected = kotlin.math.abs(form.megapixel - mp) < 0.01,
                                onClick = { viewModel.updateForm { it.copy(megapixel = mp) } },
                                label = { Text("${mp} MP") }
                            )
                        }
                    }
                    Text("畫面比例", style = MaterialTheme.typography.labelMedium)
                    FlowRow(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                        AspectRatioOption.entries.forEach { ratio ->
                            FilterChip(
                                selected = form.aspectRatio == ratio,
                                onClick = { viewModel.updateForm { it.copy(aspectRatio = ratio) } },
                                label = { Text(ratio.label) }
                            )
                        }
                    }
                }
            }

            // 5. Duration & Steps
            Card {
                Column(
                    modifier = Modifier
                        .fillMaxWidth()
                        .padding(12.dp),
                    verticalArrangement = Arrangement.spacedBy(8.dp)
                ) {
                    Row(
                        modifier = Modifier.fillMaxWidth(),
                        horizontalArrangement = Arrangement.SpaceBetween
                    ) {
                        Text("影片長度 (Duration)", style = MaterialTheme.typography.labelLarge)
                        Text(
                            text = "${form.durationSec} 秒  (${estimate.frames} 幀 @ 24fps • ${estimate.totalTokens} tokens)",
                            style = MaterialTheme.typography.bodyMedium,
                            fontWeight = FontWeight.SemiBold,
                            color = MaterialTheme.colorScheme.primary
                        )
                    }
                    Slider(
                        value = form.durationSec.toFloat(),
                        onValueChange = { v -> viewModel.updateForm { it.copy(durationSec = v.roundToInt()) } },
                        valueRange = 2f..10f,
                        steps = 7
                    )

                    Row(
                        modifier = Modifier.fillMaxWidth(),
                        horizontalArrangement = Arrangement.spacedBy(12.dp),
                        verticalAlignment = Alignment.CenterVertically
                    ) {
                        Text("蒸餾步數", style = MaterialTheme.typography.labelLarge)
                        FilterChip(
                            selected = form.steps == 2,
                            onClick = { viewModel.updateForm { it.copy(steps = 2) } },
                            label = { Text("2 Steps (快)") }
                        )
                        FilterChip(
                            selected = form.steps == 4,
                            onClick = { viewModel.updateForm { it.copy(steps = 4) } },
                            label = { Text("4 Steps (細)") }
                        )
                    }

                    Row(
                        modifier = Modifier.fillMaxWidth(),
                        horizontalArrangement = Arrangement.SpaceBetween,
                        verticalAlignment = Alignment.CenterVertically
                    ) {
                        OutlinedTextField(
                            value = form.seedText,
                            onValueChange = { txt -> viewModel.updateForm { it.copy(seedText = txt.filter { c -> c.isDigit() }) } },
                            label = { Text("Seed") },
                            keyboardOptions = KeyboardOptions(keyboardType = KeyboardType.Number),
                            singleLine = true,
                            modifier = Modifier.width(140.dp)
                        )
                        Row(verticalAlignment = Alignment.CenterVertically) {
                            Text("同步生成音訊", style = MaterialTheme.typography.bodyMedium)
                            Spacer(Modifier.width(8.dp))
                            Switch(
                                checked = form.enableAudio,
                                onCheckedChange = { checked -> viewModel.updateForm { it.copy(enableAudio = checked) } }
                            )
                        }
                    }
                }
            }

            Spacer(Modifier.height(8.dp))
        }

        // Bottom Sticky Submit Bar with Compute Time & Min RAM Estimator Labels
        HorizontalDivider()
        Surface(tonalElevation = 3.dp) {
            Row(
                modifier = Modifier
                    .fillMaxWidth()
                    .padding(horizontal = 16.dp, vertical = 10.dp),
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.SpaceBetween
            ) {
                // Two Estimator Labels right next to Submit
                Column(
                    modifier = Modifier.weight(1f),
                    verticalArrangement = Arrangement.spacedBy(3.dp)
                ) {
                    Row(verticalAlignment = Alignment.CenterVertically) {
                        Icon(
                            Icons.Default.Schedule,
                            contentDescription = "預估時間",
                            modifier = Modifier.size(14.dp),
                            tint = MaterialTheme.colorScheme.primary
                        )
                        Spacer(Modifier.width(4.dp))
                        Text(
                            text = "預估 ${estimate.formatDuration()} (${String.format("%.0f", estimate.totalTflops)} TFLOPs)",
                            style = MaterialTheme.typography.labelMedium,
                            fontWeight = FontWeight.SemiBold,
                            color = MaterialTheme.colorScheme.onSurface
                        )
                    }
                    Row(verticalAlignment = Alignment.CenterVertically) {
                        val ramColor = when (estimate.ramRiskLevel) {
                            RamRiskLevel.SAFE -> Color(0xFF2E7D32)
                            RamRiskLevel.TIGHT -> Color(0xFFEF6C00)
                            RamRiskLevel.HIGH_RISK -> Color(0xFFC62828)
                        }
                        Icon(
                            Icons.Default.Memory,
                            contentDescription = "最低可用 RAM",
                            modifier = Modifier.size(14.dp),
                            tint = ramColor
                        )
                        Spacer(Modifier.width(4.dp))
                        Text(
                            text = "最低可用 ${estimate.formatRam()} • ${estimate.ramRiskLevel.label}",
                            style = MaterialTheme.typography.labelSmall,
                            fontWeight = FontWeight.Medium,
                            color = ramColor
                        )
                    }
                }

                Spacer(Modifier.width(10.dp))

                val canSubmit = when (form.mode) {
                    GenerationMode.T2VA -> form.prompt.isNotBlank()
                    GenerationMode.I2VA -> form.firstFramePath != null
                    GenerationMode.FL2VA -> form.firstFramePath != null && form.lastFramePath != null
                }

                Button(
                    onClick = {
                        viewModel.submitCurrentTask()
                        onTaskSubmitted()
                    },
                    enabled = canSubmit
                ) {
                    Icon(Icons.Default.PlayArrow, contentDescription = null, modifier = Modifier.size(18.dp))
                    Spacer(Modifier.width(4.dp))
                    Text("送出任務")
                }
            }
        }
    }
}
