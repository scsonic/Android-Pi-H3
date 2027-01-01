package com.example.pih3video.ui

import android.app.Activity
import android.content.Context
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.filled.List
import androidx.compose.material.icons.filled.Info
import androidx.compose.material.icons.filled.MovieCreation
import androidx.compose.material.icons.filled.Settings
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.Badge
import androidx.compose.material3.BadgedBox
import androidx.compose.material3.Button
import androidx.compose.material3.Checkbox
import androidx.compose.material3.Icon
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.NavigationBar
import androidx.compose.material3.NavigationBarItem
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.LocalUriHandler
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.window.DialogProperties
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import androidx.lifecycle.viewmodel.compose.viewModel
import com.example.pih3video.model.TaskStatus

private const val PREFS_NAME = "minimax_h3_prefs"
private const val KEY_LICENSE_ACCEPTED = "minimax_h3_license_accepted_v1"

@Composable
fun PiH3App(viewModel: PiH3ViewModel = viewModel()) {
    val context = LocalContext.current
    val prefs = remember(context) { context.getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE) }
    var licenseAccepted by remember { mutableStateOf(prefs.getBoolean(KEY_LICENSE_ACCEPTED, false)) }

    var selectedTab by rememberSaveable { mutableIntStateOf(0) }
    val tasks by viewModel.tasks.collectAsStateWithLifecycle()
    val activeTaskCount = tasks.count { it.status == TaskStatus.QUEUED || it.status == TaskStatus.RUNNING }

    if (!licenseAccepted) {
        MiniMaxLicenseDialog(
            onAgree = {
                prefs.edit().putBoolean(KEY_LICENSE_ACCEPTED, true).apply()
                licenseAccepted = true
            },
            onDecline = {
                (context as? Activity)?.finishAffinity()
            }
        )
    }

    Scaffold(
        bottomBar = {
            NavigationBar {
                NavigationBarItem(
                    selected = selectedTab == 0,
                    onClick = { selectedTab = 0 },
                    icon = { Icon(Icons.Default.MovieCreation, contentDescription = "Generate") },
                    label = { Text("Generate") }
                )
                NavigationBarItem(
                    selected = selectedTab == 1,
                    onClick = { selectedTab = 1 },
                    icon = {
                        BadgedBox(
                            badge = {
                                if (activeTaskCount > 0) {
                                    Badge { Text(activeTaskCount.toString()) }
                                }
                            }
                        ) {
                            Icon(Icons.AutoMirrored.Filled.List, contentDescription = "Tasks")
                        }
                    },
                    label = { Text("Tasks") }
                )
                NavigationBarItem(
                    selected = selectedTab == 2,
                    onClick = { selectedTab = 2 },
                    icon = { Icon(Icons.Default.Settings, contentDescription = "Settings") },
                    label = { Text("Settings") }
                )
                NavigationBarItem(
                    selected = selectedTab == 3,
                    onClick = { selectedTab = 3 },
                    icon = { Icon(Icons.Default.Info, contentDescription = "About") },
                    label = { Text("About") }
                )
            }
        }
    ) { innerPadding ->
        when (selectedTab) {
            0 -> GenerateScreen(
                viewModel = viewModel,
                onTaskSubmitted = { selectedTab = 1 },
                modifier = Modifier.padding(innerPadding)
            )
            1 -> TasksScreen(
                viewModel = viewModel,
                modifier = Modifier.padding(innerPadding)
            )
            2 -> SettingsScreen(
                viewModel = viewModel,
                modifier = Modifier.padding(innerPadding)
            )
            else -> AboutScreen(
                modifier = Modifier.padding(innerPadding)
            )
        }
    }
}

@Composable
private fun MiniMaxLicenseDialog(
    onAgree: () -> Unit,
    onDecline: () -> Unit
) {
    val uriHandler = LocalUriHandler.current
    var checked by remember { mutableStateOf(false) }

    AlertDialog(
        onDismissRequest = {},
        properties = DialogProperties(
            dismissOnBackPress = false,
            dismissOnClickOutside = false
        ),
        title = {
            Text(
                text = "MiniMax-H3 License Agreement",
                style = MaterialTheme.typography.titleLarge,
                fontWeight = FontWeight.Bold
            )
        },
        text = {
            Column(
                modifier = Modifier
                    .fillMaxWidth()
                    .verticalScroll(rememberScrollState()),
                verticalArrangement = Arrangement.spacedBy(10.dp)
            ) {
                Text(
                    text = "Welcome to Android MiniMax-H3. Before using this application or downloading/running MiniMax-H3 and pi-H3 model weights on your device, please review and agree to the MiniMax-H3 Model License:",
                    style = MaterialTheme.typography.bodyMedium
                )
                Text(
                    text = "• Model weights (MiniMax-H3 / pi-H3 1.5) are governed by the official MiniMax-H3 License, including applicable attribution, acceptable use, and non-commercial / model license terms.\n" +
                        "• This app is an independent open-source Android port inspired by sfumato-ai/tela; all inference runs 100% locally on your device.\n" +
                        "• You are solely responsible for content you generate and for complying with the MiniMax-H3 License and local laws.",
                    style = MaterialTheme.typography.bodySmall,
                    color = MaterialTheme.colorScheme.onSurfaceVariant
                )
                Text(
                    text = "Read MiniMax-H3 License & Model Card ↗",
                    style = MaterialTheme.typography.labelLarge,
                    color = MaterialTheme.colorScheme.primary,
                    modifier = Modifier.clickable {
                        uriHandler.openUri("https://huggingface.co/sfumato-ai/MiniMax-H3-INT4")
                    }
                )
                Text(
                    text = "View sfumato-ai/tela GitHub ↗",
                    style = MaterialTheme.typography.labelLarge,
                    color = MaterialTheme.colorScheme.primary,
                    modifier = Modifier.clickable {
                        uriHandler.openUri("https://github.com/sfumato-ai/tela")
                    }
                )
                Row(
                    modifier = Modifier
                        .fillMaxWidth()
                        .clickable { checked = !checked }
                        .padding(top = 4.dp),
                    verticalAlignment = Alignment.CenterVertically
                ) {
                    Checkbox(
                        checked = checked,
                        onCheckedChange = { checked = it }
                    )
                    Text(
                        text = "I have read and agree to the MiniMax-H3 License Agreement.",
                        style = MaterialTheme.typography.bodySmall,
                        fontWeight = FontWeight.Medium,
                        modifier = Modifier.padding(start = 4.dp)
                    )
                }
            }
        },
        confirmButton = {
            Button(
                onClick = onAgree,
                enabled = checked
            ) {
                Text("Agree & Continue")
            }
        },
        dismissButton = {
            TextButton(onClick = onDecline) {
                Text("Decline & Exit")
            }
        }
    )
}
