package com.example.pih3video

import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import com.example.pih3video.ui.PiH3App
import com.example.pih3video.ui.theme.PiH3VideoTheme

class MainActivity : ComponentActivity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        enableEdgeToEdge()
        setContent {
            PiH3VideoTheme {
                PiH3App()
            }
        }
    }
}
