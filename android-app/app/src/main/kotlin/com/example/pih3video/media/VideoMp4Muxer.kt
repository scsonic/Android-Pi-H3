package com.example.pih3video.media

import android.content.ContentValues
import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.media.Image
import android.media.MediaCodec
import android.media.MediaCodecInfo
import android.media.MediaFormat
import android.media.MediaMuxer
import android.net.Uri
import android.os.Build
import android.os.Environment
import android.provider.MediaStore
import java.io.File
import java.io.FileInputStream
import java.nio.ByteBuffer

/**
 * Encodes DWD-decoded PNG frames (frame_0000.png .. frame_XXXX.png) into an H.264 MP4
 * using Android hardware MediaCodec (Image YUV420Flexible API) + MediaMuxer,
 * and exports the resulting MP4 to the public Movies/PiH3Video gallery folder.
 */
object VideoMp4Muxer {

    fun muxFramesToMp4(
        framesDir: File,
        outputMp4: File,
        width: Int,
        height: Int,
        fps: Int = 24
    ): Boolean {
        val frameFiles = framesDir.listFiles { f ->
            f.name.startsWith("frame_") && f.name.endsWith(".png")
        }?.sortedBy { it.name } ?: return false

        if (frameFiles.isEmpty()) return false

        outputMp4.parentFile?.mkdirs()

        // Ensure even dimensions for H.264 AVC encoder
        val encW = (width / 2) * 2
        val encH = (height / 2) * 2
        val bitRate = (encW * encH * fps * 0.20).toInt().coerceIn(2_000_000, 14_000_000)

        val format = MediaFormat.createVideoFormat(MediaFormat.MIMETYPE_VIDEO_AVC, encW, encH).apply {
            setInteger(
                MediaFormat.KEY_COLOR_FORMAT,
                MediaCodecInfo.CodecCapabilities.COLOR_FormatYUV420Flexible
            )
            setInteger(MediaFormat.KEY_BIT_RATE, bitRate)
            setInteger(MediaFormat.KEY_FRAME_RATE, fps)
            setInteger(MediaFormat.KEY_I_FRAME_INTERVAL, 1)
        }

        val codec = MediaCodec.createEncoderByType(MediaFormat.MIMETYPE_VIDEO_AVC)
        val muxer = MediaMuxer(outputMp4.absolutePath, MediaMuxer.OutputFormat.MUXER_OUTPUT_MPEG_4)
        var trackIndex = -1
        var muxerStarted = false

        try {
            codec.configure(format, null, null, MediaCodec.CONFIGURE_FLAG_ENCODE)
            codec.start()

            val bufferInfo = MediaCodec.BufferInfo()
            val frameDurationUs = 1_000_000L / fps

            for ((idx, pngFile) in frameFiles.withIndex()) {
                val rawBmp = BitmapFactory.decodeFile(pngFile.absolutePath) ?: continue
                val bmp = if (rawBmp.width != encW || rawBmp.height != encH) {
                    Bitmap.createScaledBitmap(rawBmp, encW, encH, true).also { rawBmp.recycle() }
                } else {
                    rawBmp
                }

                // Wait for an available input buffer while draining outputs so no frame is dropped
                var inIdx = -1
                var retries = 0
                while (inIdx < 0 && retries < 200) {
                    inIdx = codec.dequeueInputBuffer(10_000)
                    if (inIdx < 0) {
                        drainEncoder(
                            codec, muxer, bufferInfo, false,
                            onTrackAdded = { trackIndex = it; muxerStarted = true },
                            trackIndexProvider = { trackIndex },
                            isMuxerStarted = { muxerStarted }
                        )
                        retries++
                    }
                }
                if (inIdx < 0) {
                    bmp.recycle()
                    return false
                }

                val inputImage = runCatching { codec.getInputImage(inIdx) }.getOrNull()
                if (inputImage != null) {
                    fillImageFromBitmap(inputImage, bmp, encW, encH)
                    bmp.recycle()
                    val yuvSize = encW * encH * 3 / 2
                    codec.queueInputBuffer(inIdx, 0, yuvSize, idx * frameDurationUs, 0)
                } else {
                    val yuv = bitmapToNv12(bmp, encW, encH)
                    bmp.recycle()
                    val inBuf = codec.getInputBuffer(inIdx)
                    inBuf?.clear()
                    inBuf?.put(yuv)
                    codec.queueInputBuffer(inIdx, 0, yuv.size, idx * frameDurationUs, 0)
                }

                drainEncoder(
                    codec, muxer, bufferInfo, false,
                    onTrackAdded = { trackIndex = it; muxerStarted = true },
                    trackIndexProvider = { trackIndex },
                    isMuxerStarted = { muxerStarted }
                )
            }

            // Signal End-of-Stream
            var eosIdx = -1
            var eosRetries = 0
            while (eosIdx < 0 && eosRetries < 200) {
                eosIdx = codec.dequeueInputBuffer(10_000)
                if (eosIdx < 0) {
                    drainEncoder(
                        codec, muxer, bufferInfo, false,
                        onTrackAdded = { trackIndex = it; muxerStarted = true },
                        trackIndexProvider = { trackIndex },
                        isMuxerStarted = { muxerStarted }
                    )
                    eosRetries++
                }
            }
            if (eosIdx >= 0) {
                codec.queueInputBuffer(
                    eosIdx, 0, 0, frameFiles.size * frameDurationUs,
                    MediaCodec.BUFFER_FLAG_END_OF_STREAM
                )
            }
            drainEncoder(
                codec, muxer, bufferInfo, true,
                onTrackAdded = { trackIndex = it; muxerStarted = true },
                trackIndexProvider = { trackIndex },
                isMuxerStarted = { muxerStarted }
            )
            return outputMp4.exists() && outputMp4.length() > 0
        } finally {
            runCatching { codec.stop() }
            runCatching { codec.release() }
            if (muxerStarted) {
                runCatching { muxer.stop() }
            }
            runCatching { muxer.release() }
        }
    }

    /**
     * Copies a generated MP4 into the public Movies/PiH3Video/ folder via Android MediaStore
     * so users can view and share it directly in Gallery / Files without extra permissions.
     */
    fun exportMp4ToGallery(context: Context, sourceMp4: File, displayName: String): Uri? {
        if (!sourceMp4.exists() || sourceMp4.length() <= 0L) return null
        return runCatching {
            val resolver = context.contentResolver
            val values = ContentValues().apply {
                put(MediaStore.Video.Media.DISPLAY_NAME, displayName)
                put(MediaStore.Video.Media.MIME_TYPE, "video/mp4")
                if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
                    put(MediaStore.Video.Media.RELATIVE_PATH, "${Environment.DIRECTORY_MOVIES}/PiH3Video")
                    put(MediaStore.Video.Media.IS_PENDING, 1)
                }
            }
            val uri = resolver.insert(MediaStore.Video.Media.EXTERNAL_CONTENT_URI, values) ?: return null
            resolver.openOutputStream(uri)?.use { out ->
                FileInputStream(sourceMp4).use { input ->
                    input.copyTo(out)
                }
            }
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
                val done = ContentValues().apply { put(MediaStore.Video.Media.IS_PENDING, 0) }
                resolver.update(uri, done, null, null)
            }
            uri
        }.getOrNull()
    }

    private fun drainEncoder(
        codec: MediaCodec,
        muxer: MediaMuxer,
        bufferInfo: MediaCodec.BufferInfo,
        endOfStream: Boolean,
        onTrackAdded: (Int) -> Unit,
        trackIndexProvider: () -> Int,
        isMuxerStarted: () -> Boolean
    ) {
        var eosWaits = 0
        while (true) {
            val outIdx = codec.dequeueOutputBuffer(bufferInfo, if (endOfStream) 10_000 else 0)
            if (outIdx == MediaCodec.INFO_TRY_AGAIN_LATER) {
                if (!endOfStream) break
                if (++eosWaits > 300) break
            } else if (outIdx == MediaCodec.INFO_OUTPUT_FORMAT_CHANGED) {
                if (!isMuxerStarted()) {
                    val idx = muxer.addTrack(codec.outputFormat)
                    muxer.start()
                    onTrackAdded(idx)
                }
            } else if (outIdx >= 0) {
                val outBuf: ByteBuffer? = codec.getOutputBuffer(outIdx)
                if (outBuf != null && bufferInfo.size > 0 && isMuxerStarted()) {
                    if ((bufferInfo.flags and MediaCodec.BUFFER_FLAG_CODEC_CONFIG) == 0) {
                        outBuf.position(bufferInfo.offset)
                        outBuf.limit(bufferInfo.offset + bufferInfo.size)
                        muxer.writeSampleData(trackIndexProvider(), outBuf, bufferInfo)
                    }
                }
                codec.releaseOutputBuffer(outIdx, false)
                if ((bufferInfo.flags and MediaCodec.BUFFER_FLAG_END_OF_STREAM) != 0) break
            }
        }
    }

    /**
     * Writes RGB Bitmap pixels into Android MediaCodec's YUV_420_888 Image planes
     * respecting exact rowStride and pixelStride (works on both NV12 and I420 hardware encoders).
     */
    private fun fillImageFromBitmap(image: Image, bmp: Bitmap, width: Int, height: Int) {
        val argb = IntArray(width * height)
        bmp.getPixels(argb, 0, width, 0, 0, width, height)

        val yPlane = image.planes[0]
        val uPlane = image.planes[1]
        val vPlane = image.planes[2]

        val yBuf = yPlane.buffer
        val uBuf = uPlane.buffer
        val vBuf = vPlane.buffer

        val yRowStride = yPlane.rowStride
        val yPixStride = yPlane.pixelStride
        val uRowStride = uPlane.rowStride
        val uPixStride = uPlane.pixelStride
        val vRowStride = vPlane.rowStride
        val vPixStride = vPlane.pixelStride

        for (j in 0 until height) {
            val yRowBase = j * yRowStride
            val uvRowBaseU = (j shr 1) * uRowStride
            val uvRowBaseV = (j shr 1) * vRowStride
            for (i in 0 until width) {
                val c = argb[j * width + i]
                val r = (c shr 16) and 0xFF
                val g = (c shr 8) and 0xFF
                val b = c and 0xFF
                val y = (((66 * r + 129 * g + 25 * b + 128) shr 8) + 16).coerceIn(0, 255)
                yBuf.put(yRowBase + i * yPixStride, y.toByte())
                if ((j and 1) == 0 && (i and 1) == 0) {
                    val u = (((-38 * r - 74 * g + 112 * b + 128) shr 8) + 128).coerceIn(0, 255)
                    val v = (((112 * r - 94 * g - 18 * b + 128) shr 8) + 128).coerceIn(0, 255)
                    val uvCol = i shr 1
                    uBuf.put(uvRowBaseU + uvCol * uPixStride, u.toByte())
                    vBuf.put(uvRowBaseV + uvCol * vPixStride, v.toByte())
                }
            }
        }
    }

    private fun bitmapToNv12(bmp: Bitmap, width: Int, height: Int): ByteArray {
        val argb = IntArray(width * height)
        bmp.getPixels(argb, 0, width, 0, 0, width, height)
        val yuv = ByteArray(width * height * 3 / 2)
        var yIndex = 0
        var uvIndex = width * height
        for (j in 0 until height) {
            for (i in 0 until width) {
                val c = argb[j * width + i]
                val r = (c shr 16) and 0xFF
                val g = (c shr 8) and 0xFF
                val b = c and 0xFF
                val y = ((66 * r + 129 * g + 25 * b + 128) shr 8) + 16
                val u = ((-38 * r - 74 * g + 112 * b + 128) shr 8) + 128
                val v = ((112 * r - 94 * g - 18 * b + 128) shr 8) + 128
                yuv[yIndex++] = y.coerceIn(0, 255).toByte()
                if (j % 2 == 0 && i % 2 == 0 && uvIndex + 1 < yuv.size) {
                    yuv[uvIndex++] = u.coerceIn(0, 255).toByte()
                    yuv[uvIndex++] = v.coerceIn(0, 255).toByte()
                }
            }
        }
        return yuv
    }
}
