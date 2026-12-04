package com.example.pih3video.ui

import androidx.compose.foundation.layout.padding
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.List
import androidx.compose.material.icons.filled.MovieCreation
import androidx.compose.material.icons.filled.Settings
import androidx.compose.material3.Badge
import androidx.compose.material3.BadgedBox
import androidx.compose.material3.Icon
import androidx.compose.material3.NavigationBar
import androidx.compose.material3.NavigationBarItem
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import androidx.lifecycle.viewmodel.compose.viewModel
import com.example.pih3video.model.TaskStatus

@Composable
fun PiH3App(viewModel: PiH3ViewModel = viewModel()) {
    var selectedTab by rememberSaveable { mutableIntStateOf(0) }
    val tasks by viewModel.tasks.collectAsStateWithLifecycle()
    val activeTaskCount = tasks.count { it.status == TaskStatus.QUEUED || it.status == TaskStatus.RUNNING }

    Scaffold(
        bottomBar = {
            NavigationBar {
                NavigationBarItem(
                    selected = selectedTab == 0,
                    onClick = { selectedTab = 0 },
                    icon = { Icon(Icons.Default.MovieCreation, contentDescription = "生成") },
                    label = { Text("生成") }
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
                            Icon(Icons.Default.List, contentDescription = "任務")
                        }
                    },
                    label = { Text("任務") }
                )
                NavigationBarItem(
                    selected = selectedTab == 2,
                    onClick = { selectedTab = 2 },
                    icon = { Icon(Icons.Default.Settings, contentDescription = "設定") },
                    label = { Text("設定") }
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
            else -> SettingsScreen(
                viewModel = viewModel,
                modifier = Modifier.padding(innerPadding)
            )
        }
    }
}
