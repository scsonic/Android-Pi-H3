package com.example.pih3video.media

import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.media.MediaCodec
import android.media.MediaCodecInfo
import android.media.MediaFormat
import android.media.MediaMuxer
import java.io.File
import java.nio.ByteBuffer

/**
 * Encodes DWD-decoded PNG frames (frame_0000.png .. frame_XXXX.png) into an H.264 MP4
 * using Android hardware MediaCodec + MediaMuxer.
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

        // Ensure even dimensions for AVC encoder
        val encW = (width / 2) * 2
        val encH = (height / 2) * 2
        val bitRate = (encW * encH * fps * 0.15).toInt().coerceIn(1_500_000, 12_000_000)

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
                val yuv = bitmapToNv12(bmp, encW, encH)
                bmp.recycle()

                val inIdx = codec.dequeueInputBuffer(10_000)
                if (inIdx >= 0) {
                    val inBuf = codec.getInputBuffer(inIdx)
                    inBuf?.clear()
                    inBuf?.put(yuv)
                    codec.queueInputBuffer(inIdx, 0, yuv.size, idx * frameDurationUs, 0)
                }

                drainEncoder(codec, muxer, bufferInfo, false,
                    onTrackAdded = { trackIndex = it; muxerStarted = true },
                    trackIndexProvider = { trackIndex },
                    isMuxerStarted = { muxerStarted }
                )
            }

            // Signal EOS
            val eosIdx = codec.dequeueInputBuffer(10_000)
            if (eosIdx >= 0) {
                codec.queueInputBuffer(
                    eosIdx, 0, 0, frameFiles.size * frameDurationUs,
                    MediaCodec.BUFFER_FLAG_END_OF_STREAM
                )
            }
            drainEncoder(codec, muxer, bufferInfo, true,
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

    private fun drainEncoder(
        codec: MediaCodec,
        muxer: MediaMuxer,
        bufferInfo: MediaCodec.BufferInfo,
        endOfStream: Boolean,
        onTrackAdded: (Int) -> Unit,
        trackIndexProvider: () -> Int,
        isMuxerStarted: () -> Boolean
    ) {
        while (true) {
            val outIdx = codec.dequeueOutputBuffer(bufferInfo, if (endOfStream) 10_000 else 0)
            if (outIdx == MediaCodec.INFO_TRY_AGAIN_LATER) {
                if (!endOfStream) break
            } else if (outIdx == MediaCodec.INFO_OUTPUT_FORMAT_CHANGED) {
                if (!isMuxerStarted()) {
                    val idx = muxer.addTrack(codec.outputFormat)
                    muxer.start()
                    onTrackAdded(idx)
                }
            } else if (outIdx >= 0) {
                val outBuf: ByteBuffer? = codec.getOutputBuffer(outIdx)
                if (outBuf != null && bufferInfo.size > 0 && isMuxerStarted()) {
                    outBuf.position(bufferInfo.offset)
                    outBuf.limit(bufferInfo.offset + bufferInfo.size)
                    muxer.writeSampleData(trackIndexProvider(), outBuf, bufferInfo)
                }
                codec.releaseOutputBuffer(outIdx, false)
                if ((bufferInfo.flags and MediaCodec.BUFFER_FLAG_END_OF_STREAM) != 0) break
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
