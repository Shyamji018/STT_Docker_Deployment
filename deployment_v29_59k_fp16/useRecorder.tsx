import { useState, useRef, useCallback, useEffect } from "react"
import { arrayBufferToBase64, encodeWAV } from "./recorderUtils"

type Segment = {
  id: number
  data: Int16Array
  timestamp: string
  duration: string
}

type TranscribeResult = {
  text: string
  duration: number
  latency: number
  vad_passed: boolean
  detail: string
}

export const SAMPLE_RATE = 16000
export const CHANNELS = 1
export const PAUSE_THRESHOLD = 150
export const PAUSE_DURATION = 0.5
export const SAMPLES_PER_PAUSE = Math.floor(PAUSE_DURATION * SAMPLE_RATE)
export const MAX_SEGMENT_DURATION_SECONDS = 15
export const SPEECH_ENERGY_THRESHOLD = 300
export const ZERO_CROSSING_THRESHOLD = 0.15
export const MIN_SPEECH_RATIO = 0.05
export const MIN_SEGMENT_DURATION = 1
export const DEBUG_NOISE_DETECTION = false

// ASR API endpoint - set this to your Docker service URL
const ASR_API_URL = process.env.NEXT_PUBLIC_ASR_API_URL || process.env.REACT_APP_ASR_API_URL || "http://localhost:8080"

export const useAudioRecorder = () => {
  const [isRecording, setIsRecording] = useState(false)
  const recordingRef = useRef<boolean>(false)
  const [status, setStatus] = useState("Ready")
  const [audioSegments, setAudioSegments] = useState<Segment[]>([])

  const audioContextRef = useRef<AudioContext | null>(null)
  const audioRecordStarted = useRef<boolean>(false)
  const mediaStreamRef = useRef<MediaStream | null>(null)
  const processorRef = useRef<AudioWorkletNode | null>(null)
  const bufferRef = useRef(new Int16Array(0))
  const silenceCounterRef = useRef(0)
  const onAudioSegmentRef = useRef<((data: string, url: string) => void) | null>(null)
  const onTranscriptionRef = useRef<((result: TranscribeResult) => void) | null>(null)

  const float32ToInt16 = useCallback((float32Array: Float32Array) => {
    const int16Array = new Int16Array(float32Array.length)
    for (let i = 0; i < float32Array.length; i++) {
      int16Array[i] = Math.max(-32768, Math.min(32767, float32Array[i] * 32768))
    }
    return int16Array
  }, [])

  const isNoiseOnly = useCallback((audioData: Int16Array) => {
    try {
      const segmentDuration = audioData.length / SAMPLE_RATE
      if (segmentDuration < MIN_SEGMENT_DURATION) {
        if (DEBUG_NOISE_DETECTION) {
          console.log(`Segment too short: ${segmentDuration.toFixed(2)}s < ${MIN_SEGMENT_DURATION}s threshold`)
        }
        return true
      }

      const floatData = new Float32Array(audioData.length)
      for (let i = 0; i < audioData.length; i++) {
        floatData[i] = audioData[i] / 32768.0
      }

      const frameSize = 256
      const frameStep = 128
      let speechFrames = 0
      let totalFrames = 0

      for (let i = 0; i < floatData.length - frameSize; i += frameStep) {
        const frame = floatData.slice(i, i + frameSize)
        totalFrames++

        let energy = 0
        for (let j = 0; j < frame.length; j++) {
          energy += frame[j] * frame[j]
        }
        energy /= frame.length

        let zeroCrossings = 0
        for (let j = 1; j < frame.length; j++) {
          if (frame[j] >= 0 !== frame[j - 1] >= 0) {
            zeroCrossings++
          }
        }
        const zcr = zeroCrossings / (frame.length - 1)

        const energyThreshold = Math.pow(SPEECH_ENERGY_THRESHOLD / 32768.0, 2)
        if (energy > energyThreshold && zcr < ZERO_CROSSING_THRESHOLD) {
          speechFrames++
        }
      }

      if (totalFrames > 0) {
        const speechRatio = speechFrames / totalFrames
        if (DEBUG_NOISE_DETECTION) {
          console.log(`Speech ratio: ${speechRatio.toFixed(4)} (threshold: ${MIN_SPEECH_RATIO})`)
        }
        return speechRatio < MIN_SPEECH_RATIO
      }
      return true
    } catch (error) {
      console.error("Error in noise detection:", error)
      return false
    }
  }, [])

  const sendToASR = useCallback(async (base64Audio: string) => {
    try {
      const response = await fetch(`${ASR_API_URL}/transcribe`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ audio: base64Audio }),
      })

      if (!response.ok) {
        console.error("ASR API error:", response.status, await response.text())
        return
      }

      const result: TranscribeResult = await response.json()
      if (onTranscriptionRef.current) {
        onTranscriptionRef.current(result)
      }
    } catch (error) {
      console.error("ASR API call failed:", error)
    }
  }, [])

  const processAudioChunk = useCallback(
    (audioData: Int16Array, isFinal = false) => {
      try {
        if (!recordingRef.current) return

        const currentBuffer = bufferRef.current
        const newBuffer = new Int16Array(currentBuffer.length + audioData.length)
        newBuffer.set(currentBuffer)
        newBuffer.set(audioData, currentBuffer.length)
        bufferRef.current = newBuffer

        let sumSquares = 0
        for (let i = 0; i < audioData.length; i++) {
          sumSquares += audioData[i] * audioData[i]
        }
        const energy = Math.sqrt(sumSquares / audioData.length + 1e-10)

        if (energy < PAUSE_THRESHOLD || isFinal) {
          silenceCounterRef.current += audioData.length

          const currentSilenceCounter = silenceCounterRef.current
          const currentBufferLength = bufferRef.current.length
          if ((currentSilenceCounter >= SAMPLES_PER_PAUSE && currentBufferLength > SAMPLES_PER_PAUSE) || isFinal) {
            let audioToProcess: Int16Array
            if (isFinal) {
              audioToProcess = bufferRef.current
            } else {
              audioToProcess = bufferRef.current.slice(0, currentBufferLength - currentSilenceCounter)
            }

            if (audioToProcess.length > 0) {
              if (isNoiseOnly(audioToProcess)) {
                if (DEBUG_NOISE_DETECTION) {
                  console.log("\n[LIVE] Detected noise-only segment, skipping")
                }
              } else {
                const segment = {
                  id: Date.now() + Math.random(),
                  data: audioToProcess,
                  timestamp: new Date().toLocaleTimeString(),
                  duration: (audioToProcess.length / SAMPLE_RATE).toFixed(2),
                }

                setAudioSegments((prev) => [...prev, segment])

                const wavBuffer = encodeWAV(audioToProcess)
                const data = arrayBufferToBase64(wavBuffer)
                const blob = new Blob([wavBuffer], { type: 'audio/wav' })
                const url = URL.createObjectURL(blob)

                if (onAudioSegmentRef.current) {
                  onAudioSegmentRef.current(data, url)
                }

                // Send to ASR API for transcription
                void sendToASR(data)
              }
            }

            if (!isFinal) {
              bufferRef.current = bufferRef.current.slice(currentBufferLength - currentSilenceCounter)
            } else {
              bufferRef.current = new Int16Array(0)
            }
            silenceCounterRef.current = 0
          }
        } else {
          silenceCounterRef.current = 0
        }
      } catch (error) {
        setStatus(`Error: ${(error as Error).message}`)
        recordingRef.current = false
        setIsRecording(false)
        throw error
      }
    },
    [isNoiseOnly, sendToASR],
  )

  const startRecording = useCallback(async () => {
    try {
      if (!isRecording) {
        setStatus("Initializing...")
        if (!audioRecordStarted.current) {
          audioRecordStarted.current = true
          mediaStreamRef.current = await navigator.mediaDevices.getUserMedia({
            audio: {
              echoCancellation: true,
              noiseSuppression: true,
              autoGainControl: true,
              sampleRate: SAMPLE_RATE,
              channelCount: CHANNELS,
            },
          })

          // @ts-expect-error 'handled for webkit'
          audioContextRef.current = new (window.AudioContext || window.webkitAudioContext)({
            sampleRate: SAMPLE_RATE,
          })

          await audioContextRef.current.audioWorklet.addModule("processor.js")
          const source = audioContextRef.current.createMediaStreamSource(mediaStreamRef.current)

          const biquadFilter = audioContextRef.current.createBiquadFilter()
          biquadFilter.type = "bandpass"
          biquadFilter.frequency.value = 1800
          biquadFilter.Q.value = 0.7
          biquadFilter.gain.value = 3.0

          const workletNode = new AudioWorkletNode(audioContextRef.current, "my-audio-processor")

          workletNode.port.onmessage = (event) => {
            if (!recordingRef.current) return
            const float32Array = event.data as Float32Array
            if (float32Array) {
              const int16Data = float32ToInt16(float32Array)
              processAudioChunk(int16Data)
            }
          }

          processorRef.current = workletNode

          source.connect(biquadFilter)
          biquadFilter.connect(workletNode)
          workletNode.connect(audioContextRef.current.destination)

          bufferRef.current = new Int16Array(0)
          silenceCounterRef.current = 0
          setAudioSegments([])
          setIsRecording(true)
          recordingRef.current = true
          setStatus("Recording started. Speak now...")
        }
      }
    } catch (error: unknown) {
      setStatus(`Error starting recording: ${(error as Error).message}`)
      recordingRef.current = false
      setIsRecording(false)
      throw error
    }
  }, [float32ToInt16, processAudioChunk, isRecording])

  const stopRecording = useCallback(async () => {
    try {
      audioRecordStarted.current = false
      recordingRef.current = false
      setIsRecording(false)
      setStatus("Processing...")

      if (bufferRef.current.length > 0) {
        processAudioChunk(new Int16Array(0), true)
      }

      if (processorRef.current) {
        processorRef.current.disconnect()
        processorRef.current = null
      }

      if (mediaStreamRef.current) {
        mediaStreamRef.current.getTracks().forEach((track) => {
          track.stop()
          track.enabled = false
        })
        mediaStreamRef.current = null
      }
      if (audioContextRef.current) {
        await audioContextRef.current.close()
        audioContextRef.current = null
      }

      setStatus("Recording stopped")
    } catch (error) {
      setStatus(`Error stopping recording: ${(error as Error).message}`)
    }
  }, [processAudioChunk])

  const clearSegments = useCallback(() => {
    setAudioSegments([])
    setStatus("Ready")
  }, [])

  const setOnAudioSegment = useCallback((callback: (data: string, url: string) => void) => {
    onAudioSegmentRef.current = callback
  }, [])

  const setOnTranscription = useCallback((callback: (result: TranscribeResult) => void) => {
    onTranscriptionRef.current = callback
  }, [])

  useEffect(() => {
    return () => {
      if (recordingRef.current && stopRecording) {
        void stopRecording()
      }
    }
  }, [stopRecording])

  return {
    isRecording,
    status,
    audioSegments,
    startRecording,
    stopRecording,
    clearSegments,
    setOnAudioSegment,
    setOnTranscription,
  }
}
