package com.example.pih3video.ui

import android.content.Intent
import android.content.IntentFilter
import android.os.BatteryManager
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.PickVisualMediaRequest
import androidx.activity.result.contract.ActivityResultContracts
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
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.input.KeyboardType
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import com.example.pih3video.estimator.RamRiskLevel
import com.example.pih3video.model.AspectRatioOption
import com.example.pih3video.model.GenerationMode
import com.example.pih3video.model.TaskStatus
import com.example.pih3video.prompt.H3CameraPreset
import com.example.pih3video.prompt.H3StylePreset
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
    val promptHistory by viewModel.promptHistory.collectAsStateWithLifecycle()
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
                text = "Android-Tela Generation",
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

            // 2. Prompt + Built-in H3 Prompt Rewriter (same Qwen3-VL-4B text encoder, zero extra RAM)
            OutlinedTextField(
                value = form.prompt,
                onValueChange = { txt -> viewModel.updateForm { it.copy(prompt = txt) } },
                label = { Text("Prompt") },
                minLines = 3,
                maxLines = 6,
                modifier = Modifier.fillMaxWidth()
            )
            Card(
                colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.surfaceVariant.copy(alpha = 0.45f))
            ) {
                Column(
                    modifier = Modifier
                        .fillMaxWidth()
                        .padding(10.dp),
                    verticalArrangement = Arrangement.spacedBy(8.dp)
                ) {
                    Row(
                        modifier = Modifier.fillMaxWidth(),
                        horizontalArrangement = Arrangement.SpaceBetween,
                        verticalAlignment = Alignment.CenterVertically
                    ) {
                        Row(verticalAlignment = Alignment.CenterVertically) {
                            Text("H3 Prompt Enhancer", style = MaterialTheme.typography.labelLarge)
                            Spacer(Modifier.width(8.dp))
                            Switch(
                                checked = form.autoFormatH3,
                                onCheckedChange = { checked -> viewModel.updateForm { it.copy(autoFormatH3 = checked) } }
                            )
                        }
                        OutlinedButton(onClick = { viewModel.rewriteCurrentPrompt() }) {
                            Text("✨ Enhance Preview", style = MaterialTheme.typography.labelMedium)
                        }
                    }
                    FlowRow(
                        horizontalArrangement = Arrangement.spacedBy(6.dp),
                        verticalArrangement = Arrangement.spacedBy(4.dp)
                    ) {
                        H3StylePreset.entries.forEach { preset ->
                            FilterChip(
                                selected = form.h3Style == preset,
                                onClick = { viewModel.updateForm { it.copy(h3Style = preset) } },
                                label = { Text(preset.label, style = MaterialTheme.typography.labelSmall) }
                            )
                        }
                    }
                    FlowRow(
                        horizontalArrangement = Arrangement.spacedBy(6.dp),
                        verticalArrangement = Arrangement.spacedBy(4.dp)
                    ) {
                        H3CameraPreset.entries.forEach { cam ->
                            FilterChip(
                                selected = form.h3Camera == cam,
                                onClick = { viewModel.updateForm { it.copy(h3Camera = cam) } },
                                label = { Text(cam.label, style = MaterialTheme.typography.labelSmall) }
                            )
                        }
                    }
                    if (viewModel.hasCachedPromptBin(form.prompt)) {
                        Text(
                            text = "⚡ Cached Text Encoder .bin hit (skipping text encoding)",
                            style = MaterialTheme.typography.labelSmall,
                            color = Color(0xFF2E7D32)
                        )
                    }
                }
            }

            if (promptHistory.isNotEmpty()) {
                Card(
                    colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.surfaceVariant.copy(alpha = 0.35f))
                ) {
                    Column(
                        modifier = Modifier
                            .fillMaxWidth()
                            .padding(10.dp),
                        verticalArrangement = Arrangement.spacedBy(6.dp)
                    ) {
                        Text(
                            text = "📜 Prompt History & .bin Cache (tap to apply)",
                            style = MaterialTheme.typography.labelLarge
                        )
                        promptHistory.take(6).forEach { entry ->
                            val statusLabel = when (entry.status) {
                                TaskStatus.COMPLETED -> "✅ Done"
                                TaskStatus.FAILED -> "❌ Failed"
                                TaskStatus.CANCELLED -> "⏹ Cancelled"
                                else -> entry.status.label
                            }
                            val binKb = entry.textBinSizeBytes / 1024L
                            val cacheTag = when {
                                entry.cacheHit -> "⚡ Cache Hit"
                                binKb > 0L -> "💾 .bin ${binKb}KB"
                                else -> "No Cache"
                            }
                            Surface(
                                tonalElevation = 1.dp,
                                shape = MaterialTheme.shapes.small,
                                modifier = Modifier
                                    .fillMaxWidth()
                                    .clickable { viewModel.applyHistoryEntry(entry) }
                            ) {
                                Column(modifier = Modifier.padding(8.dp)) {
                                    Text(
                                        text = entry.prompt.replace("\n", " "),
                                        maxLines = 2,
                                        overflow = TextOverflow.Ellipsis,
                                        style = MaterialTheme.typography.bodySmall
                                    )
                                    Spacer(Modifier.height(2.dp))
                                    Text(
                                        text = "$statusLabel • ${entry.formatElapsed()} • ${entry.width}×${entry.height} (${entry.frames}f) • $cacheTag",
                                        style = MaterialTheme.typography.labelSmall,
                                        color = MaterialTheme.colorScheme.onSurfaceVariant
                                    )
                                }
                            }
                        }
                    }
                }
            }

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
                        Text("Reference Keyframes (Image / First-Last Frame)", style = MaterialTheme.typography.labelLarge)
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
                                    text = form.firstFramePath?.let { "First: ${File(it).name}" } ?: "Select First Frame",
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
                                        text = form.lastFramePath?.let { "Last: ${File(it).name}" } ?: "Select Last Frame",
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
                        Text("Resolution (Megapixel)", style = MaterialTheme.typography.labelLarge)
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
                    Text("Aspect Ratio", style = MaterialTheme.typography.labelMedium)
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
                        Text("Duration", style = MaterialTheme.typography.labelLarge)
                        Text(
                            text = "${form.durationSec}s  (${estimate.frames} frames @ 24fps • ${estimate.totalTokens} tokens)",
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
                        Text("Steps", style = MaterialTheme.typography.labelLarge)
                        FilterChip(
                            selected = form.steps == 2,
                            onClick = { viewModel.updateForm { it.copy(steps = 2) } },
                            label = { Text("2 Steps (Fast)") }
                        )
                        FilterChip(
                            selected = form.steps == 4,
                            onClick = { viewModel.updateForm { it.copy(steps = 4) } },
                            label = { Text("4 Steps (Fine)") }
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
                            Text("Joint Audio", style = MaterialTheme.typography.bodyMedium)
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
                            contentDescription = "Estimated time",
                            modifier = Modifier.size(14.dp),
                            tint = MaterialTheme.colorScheme.primary
                        )
                        Spacer(Modifier.width(4.dp))
                        Text(
                            text = "Est. ${estimate.formatDuration()} (${String.format("%.0f", estimate.totalTflops)} TFLOPs)",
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
                            contentDescription = "Minimum free RAM",
                            modifier = Modifier.size(14.dp),
                            tint = ramColor
                        )
                        Spacer(Modifier.width(4.dp))
                        Text(
                            text = "Min free ${estimate.formatRam()} • ${estimate.ramRiskLevel.label}",
                            style = MaterialTheme.typography.labelSmall,
                            fontWeight = FontWeight.Medium,
                            color = ramColor
                        )
                    }
                    val context = LocalContext.current
                    val batteryIntent = context.registerReceiver(null, IntentFilter(Intent.ACTION_BATTERY_CHANGED))
                    val plugged = batteryIntent?.getIntExtra(BatteryManager.EXTRA_PLUGGED, 0) ?: 0
                    val isCharging = plugged != 0
                    Text(
                        text = if (isCharging) {
                            "⚡ Power connected • Sustained performance ready"
                        } else {
                            "🔌 Plug in charger & keep device cool for long renders"
                        },
                        style = MaterialTheme.typography.labelSmall,
                        color = if (isCharging) Color(0xFF2E7D32) else Color(0xFFEF6C00)
                    )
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
                    Text("Submit")
                }
            }
        }
    }
}
