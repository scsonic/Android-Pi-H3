import AVFoundation
import CoreGraphics
import CoreVideo
import Foundation
import Photos
import UIKit

/// Hardware-accelerated H.264 MP4 muxer for iOS using AVAssetWriter + Photos export.
enum VideoMp4Muxer {
    static func muxFramesToMp4(
        framesDir: URL,
        outputMp4: URL,
        width: Int,
        height: Int,
        fps: Int = 24
    ) async -> Bool {
        let fm = FileManager.default
        guard let allFiles = try? fm.contentsOfDirectory(at: framesDir, includingPropertiesForKeys: nil) else {
            return false
        }
        let frameFiles = allFiles
            .filter { $0.lastPathComponent.hasPrefix("frame_") && $0.pathExtension.lowercased() == "png" }
            .sorted { $0.lastPathComponent < $1.lastPathComponent }
        guard !frameFiles.isEmpty else { return false }

        let encW = (width / 2) * 2
        let encH = (height / 2) * 2
        if fm.fileExists(atPath: outputMp4.path) {
            try? fm.removeItem(at: outputMp4)
        }
        try? fm.createDirectory(at: outputMp4.deletingLastPathComponent(), withIntermediateDirectories: true)

        guard let writer = try? AVAssetWriter(outputURL: outputMp4, fileType: .mp4) else {
            return false
        }
        let bitRate = min(max(Int(Double(encW * encH * fps) * 0.20), 2_000_000), 14_000_000)
        let settings: [String: Any] = [
            AVVideoCodecKey: AVVideoCodecType.h264,
            AVVideoWidthKey: encW,
            AVVideoHeightKey: encH,
            AVVideoCompressionPropertiesKey: [
                AVVideoAverageBitRateKey: bitRate,
                AVVideoProfileLevelKey: AVVideoProfileLevelH264HighAutoLevel,
            ],
        ]
        let input = AVAssetWriterInput(mediaType: .video, outputSettings: settings)
        input.expectsMediaDataInRealTime = false
        let adaptorAttrs: [String: Any] = [
            kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32ARGB,
            kCVPixelBufferWidthKey as String: encW,
            kCVPixelBufferHeightKey as String: encH,
        ]
        let adaptor = AVAssetWriterInputPixelBufferAdaptor(
            assetWriterInput: input,
            sourcePixelBufferAttributes: adaptorAttrs
        )
        guard writer.canAdd(input) else { return false }
        writer.add(input)
        guard writer.startWriting() else { return false }
        writer.startSession(atSourceTime: .zero)

        let frameDuration = CMTime(value: 1, timescale: CMTimeScale(fps))
        for (idx, pngURL) in frameFiles.enumerated() {
            while !input.isReadyForMoreMediaData {
                try? await Task.sleep(nanoseconds: 5_000_000)
            }
            guard let uiImg = UIImage(contentsOfFile: pngURL.path),
                  let cgImg = uiImg.cgImage,
                  let pb = makePixelBuffer(from: cgImg, width: encW, height: encH, pool: adaptor.pixelBufferPool) else {
                continue
            }
            let pts = CMTimeMultiply(frameDuration, multiplier: Int32(idx))
            adaptor.append(pb, withPresentationTime: pts)
        }

        input.markAsFinished()
        await withCheckedContinuation { cont in
            writer.finishWriting { cont.resume() }
        }
        return writer.status == .completed && fm.fileExists(atPath: outputMp4.path)
    }

    static func saveToPhotosLibrary(mp4URL: URL) async -> Bool {
        let status = await PHPhotoLibrary.requestAuthorization(for: .addOnly)
        guard status == .authorized || status == .limited else { return false }
        return await withCheckedContinuation { cont in
            PHPhotoLibrary.shared().performChanges({
                PHAssetChangeRequest.creationRequestForAssetFromVideo(atFileURL: mp4URL)
            }) { ok, _ in
                cont.resume(returning: ok)
            }
        }
    }

    private static func makePixelBuffer(
        from cgImage: CGImage,
        width: Int,
        height: Int,
        pool: CVPixelBufferPool?
    ) -> CVPixelBuffer? {
        var pixelBuffer: CVPixelBuffer?
        if let pool {
            CVPixelBufferPoolCreatePixelBuffer(kCFAllocatorDefault, pool, &pixelBuffer)
        } else {
            CVPixelBufferCreate(
                kCFAllocatorDefault, width, height,
                kCVPixelFormatType_32ARGB, nil, &pixelBuffer
            )
        }
        guard let pb = pixelBuffer else { return nil }
        CVPixelBufferLockBaseAddress(pb, [])
        defer { CVPixelBufferUnlockBaseAddress(pb, []) }
        guard let ctx = CGContext(
            data: CVPixelBufferGetBaseAddress(pb),
            width: width,
            height: height,
            bitsPerComponent: 8,
            bytesPerRow: CVPixelBufferGetBytesPerRow(pb),
            space: CGColorSpaceCreateDeviceRGB(),
            bitmapInfo: CGImageAlphaInfo.noneSkipFirst.rawValue
        ) else { return nil }
        ctx.draw(cgImage, in: CGRect(x: 0, y: 0, width: width, height: height))
        return pb
    }
}
