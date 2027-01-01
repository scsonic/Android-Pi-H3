package com.example.pih3video.ui

import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.filled.OpenInNew
import androidx.compose.material3.Card
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.Icon
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalUriHandler
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp

private data class CreditLink(
    val title: String,
    val subtitle: String,
    val url: String
)

@Composable
fun AboutScreen(modifier: Modifier = Modifier) {
    val uriHandler = LocalUriHandler.current
    val links = listOf(
        CreditLink(
            title = "Tela (sfumato-ai/tela)",
            subtitle = "Upstream bare-metal C++20 DiT engine, W4A8 quantization, Spark/Sage Attention, LiteCa TTC & Spectral Tracing.",
            url = "https://github.com/sfumato-ai/tela"
        ),
        CreditLink(
            title = "MiniMax-H3 Foundation Model",
            subtitle = "50-layer multimodal Video + Audio Diffusion Transformer (MiniMax-AI / sfumato-ai/MiniMax-H3-INT4).",
            url = "https://huggingface.co/sfumato-ai/MiniMax-H3-INT4"
        ),
        CreditLink(
            title = "pi-H3 1.5 (2-Step & 4-Step + SolH3DWDHead)",
            subtitle = "Few-step distilled pi-H3 2-Step / 4-Step video models and direct-to-pixel SolH3DWDHead decoder.",
            url = "https://huggingface.co/sfumato-ai/pi-H3"
        ),
        CreditLink(
            title = "Android MiniMax-H3 GitHub (scsonic/android-tela)",
            subtitle = "Android port with ARM64 NEON i8mm/SDOT, Adreno OpenCL, Vulkan 1.3 W4A8 & Qualcomm Hexagon NPU Tri-Engine.",
            url = "https://github.com/scsonic/android-tela"
        ),
        CreditLink(
            title = "ASFT Container & Weights (evankuo/ASFT)",
            subtitle = "4KB-aligned Android SafeTensors (.asft) layer-by-layer streaming weights & converter scripts.",
            url = "https://huggingface.co/evankuo/ASFT"
        )
    )

    Column(
        modifier = modifier
            .fillMaxSize()
            .verticalScroll(rememberScrollState())
            .padding(16.dp),
        verticalArrangement = Arrangement.spacedBy(12.dp)
    ) {
        Text(
            text = "About Android MiniMax-H3",
            style = MaterialTheme.typography.headlineSmall,
            fontWeight = FontWeight.Bold
        )

        Card {
            Column(
                modifier = Modifier
                    .fillMaxWidth()
                    .padding(14.dp),
                verticalArrangement = Arrangement.spacedBy(8.dp)
            ) {
                Text(
                    text = "Android MiniMax-H3 v0.4.3",
                    style = MaterialTheme.typography.titleMedium,
                    fontWeight = FontWeight.SemiBold
                )
                Text(
                    text = "Android MiniMax-H3 is an on-device Android port inspired by sfumato-ai/tela, bringing MiniMax-H3 and pi-H3 1.5 (2-Step, 4-Step & Ref2VA) video + audio generation directly to mobile hardware with 100% offline inference.",
                    style = MaterialTheme.typography.bodyMedium
                )
                Text(
                    text = "Using ASFT 4KB-aligned layer-by-layer streaming, double-buffered RingFeeder, Tri-Engine heterogeneous GEMM (Hexagon NPU + Vulkan 1.3 W4A8 + ARM64 SDOT), LiteCa TTC step caching, and Spectral Tracing 2D DCT-II diffusion, 50-layer video DiT models run cleanly within mobile RAM limits.",
                    style = MaterialTheme.typography.bodySmall,
                    color = MaterialTheme.colorScheme.onSurfaceVariant
                )
            }
        }

        Text(
            text = "Upstream Projects & Credits",
            style = MaterialTheme.typography.titleMedium,
            fontWeight = FontWeight.SemiBold
        )

        Card {
            Column(modifier = Modifier.fillMaxWidth()) {
                links.forEachIndexed { idx, item ->
                    Row(
                        modifier = Modifier
                            .fillMaxWidth()
                            .clickable { uriHandler.openUri(item.url) }
                            .padding(horizontal = 14.dp, vertical = 12.dp),
                        horizontalArrangement = Arrangement.SpaceBetween,
                        verticalAlignment = Alignment.CenterVertically
                    ) {
                        Column(
                            modifier = Modifier
                                .weight(1f)
                                .padding(end = 10.dp),
                            verticalArrangement = Arrangement.spacedBy(3.dp)
                        ) {
                            Text(
                                text = item.title,
                                style = MaterialTheme.typography.titleSmall,
                                fontWeight = FontWeight.SemiBold
                            )
                            Text(
                                text = item.subtitle,
                                style = MaterialTheme.typography.bodySmall,
                                color = MaterialTheme.colorScheme.onSurfaceVariant
                            )
                            Text(
                                text = item.url,
                                style = MaterialTheme.typography.labelSmall,
                                color = MaterialTheme.colorScheme.primary
                            )
                        }
                        Icon(
                            imageVector = Icons.AutoMirrored.Filled.OpenInNew,
                            contentDescription = "Open link",
                            tint = MaterialTheme.colorScheme.primary
                        )
                    }
                    if (idx < links.lastIndex) {
                        HorizontalDivider(modifier = Modifier.padding(horizontal = 14.dp))
                    }
                }
            }
        }
    }
}
