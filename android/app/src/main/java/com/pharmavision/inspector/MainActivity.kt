package com.pharmavision.inspector

import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.lifecycle.viewmodel.compose.viewModel
import com.pharmavision.inspector.ui.InspectorScreen
import com.pharmavision.inspector.ui.theme.PharmaVisionTheme

class MainActivity : ComponentActivity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        enableEdgeToEdge()
        setContent {
            PharmaVisionTheme {
                val viewModel: InspectorViewModel = viewModel()
                InspectorScreen(viewModel)
            }
        }
    }
}
