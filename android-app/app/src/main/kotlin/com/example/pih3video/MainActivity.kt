package com.example.pih3video

import android.content.Context
import android.os.Build
import android.os.Bundle
import android.os.PowerManager
import android.view.WindowManager
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import com.example.pih3video.ui.PiH3App
import com.example.pih3video.ui.theme.PiH3VideoTheme

class MainActivity : ComponentActivity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        enableEdgeToEdge()
        // Keep device awake & request Qualcomm/Android sustained performance clocks during long renders
        window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.N) {
            val pm = getSystemService(Context.POWER_SERVICE) as? PowerManager
            if (pm?.isSustainedPerformanceModeSupported == true) {
                runCatching { window.setSustainedPerformanceMode(true) }
            }
        }
        setContent {
            PiH3VideoTheme {
                PiH3App()
            }
        }
    }
}
