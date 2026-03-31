<template>
  <view class="page">
    <!-- ===== 顶部：面试官区域 ===== -->
    <view class="top-area">
      <view class="interviewer-col">
        <!-- 面试官头像（占位图，后续替换为真实图片） -->
        <view class="avatar-wrap">
          <image
            class="avatar-img"
            :src="avatarSrc || '/static/interviewer_avatar.png'"
            mode="aspectFill"
            @error="onAvatarError"
          />
          <view class="avatar-wave" :class="{ active: isPlaying }"></view>
        </view>
        <text class="interviewer-name">AI 面试官</text>
      </view>

      <view class="question-col">
        <view class="question-badge">
          <text class="badge-text">当前问题</text>
          <text class="round-tag">第 {{ currentRound }} / {{ totalRounds }} 轮</text>
        </view>
        <scroll-view class="question-scroll" scroll-y>
          <text class="question-text">{{ currentQuestion || '面试即将开始...' }}</text>
        </scroll-view>
        <!-- 播放问题按钮（Mock TTS 音频） -->
        <view v-if="currentAudioUrl" class="play-row">
          <button class="play-btn" :class="{ playing: isPlaying }" @tap="playQuestionAudio">
            <text>{{ isPlaying ? '⏸ 停止' : '🔊 播放问题' }}</text>
          </button>
        </view>
      </view>
    </view>

    <!-- ===== 底部：用户区域 ===== -->
    <view class="bottom-area">
      <!-- TODO: 摄像头浮窗（后续接入） -->
      <!-- <view class="camera-floating" :class="{ minimized: cameraMinimized }" @tap="toggleCameraMinimize">
        <video v-if="cameraActive && !cameraMinimized" ref="cameraElement" class="camera-video" :autoplay="true" :muted="true" playsinline />
        <canvas v-else ref="cameraCanvas" class="camera-canvas" />
        <image v-if="cameraFrame && cameraMinimized" class="camera-thumb" :src="cameraFrame" mode="aspectFill" />
        <view v-else-if="!cameraActive" class="camera-placeholder"><text class="cam-icon">📷</text></view>
        <view class="camera-wave" :class="{ recording: isRecording }"></view>
        <text class="cam-minimize-hint">{{ cameraMinimized ? '⬆' : '⬇' }}</text>
      </view> -->

      <!-- 语音录制控制区 -->
      <view class="voice-panel">
        <!-- 识别出的文字预览 -->
        <view v-if="recognizedText" class="recognized-wrap">
          <text class="recognized-label">识别内容：</text>
          <text class="recognized-text">{{ recognizedText }}</text>
        </view>

        <!-- 实时字幕（AI 回复） -->
        <view v-if="liveCaption" class="caption-wrap">
          <text class="caption-text">{{ liveCaption }}</text>
        </view>

        <!-- 情绪提示（紧张/微笑安抚语） -->
        <view v-if="showEmotionNote" class="emotion-note">
          <text class="emotion-note-text">{{ showEmotionNote }}</text>
        </view>

        <!-- 录制状态 -->
        <view class="record-status">
          <text v-if="isRecording" class="status-recording">● 录音中</text>
          <text v-else-if="thinking" class="status-thinking">⏳ AI 处理中...</text>
          <text v-else class="status-idle">点击麦克风开始说话</text>
        </view>

        <!-- 录音按钮组 -->
        <view class="record-actions">
          <!-- 主录制按钮（Wave Ball） -->
          <view class="mic-wave-wrap" :class="{ recording: isRecording }" @tap="toggleRecording">
            <view class="wave w1"></view>
            <view class="wave w2"></view>
            <view class="wave w3"></view>
            <view class="mic-btn" :class="{ recording: isRecording }">
              <text class="mic-icon">{{ isRecording ? '⏹' : '🎤' }}</text>
            </view>
          </view>

          <!-- 完成按钮（显示录音完成状态） -->
          <view class="done-status">
            <button
              v-if="!isRecording && hasRecorded"
              class="done-btn"
              :disabled="thinking"
              @tap="submitVoiceAnswer"
            >提交回答</button>
            <text v-else-if="isRecording" class="tap-hint">点击结束说话</text>
            <text v-else class="tap-hint">点击开始说话</text>
          </view>
        </view>

        <!-- 结束面试 -->
        <view class="end-row">
          <text class="end-link" @tap="confirmEndInterview">结束面试</text>
        </view>
      </view>
    </view>

    <!-- ===== 决策弹窗（checkpoint） ===== -->
    <view v-if="awaitChoice" class="decision-overlay">
      <view class="decision-card">
        <text class="decision-title">阶段性总结</text>
        <text class="decision-review">{{ checkpointReview }}</text>
        <text class="decision-hint">已完成第 {{ currentRound }} 题，请选择：</text>
        <view class="decision-btns">
          <button class="btn-continue" :disabled="decisionLoading" @tap="submitDecision('continue')">
            继续问答（+5题）
          </button>
          <button class="btn-end" :disabled="decisionLoading" @tap="submitDecision('end')">
            结束面试
          </button>
        </view>
      </view>
    </view>
  </view>
</template>

<script setup>
import { nextTick, onMounted, onUnmounted, ref } from 'vue'
import { onLoad } from '@dcloudio/uni-app'
import {
  analyzeInterviewApi,
  answerVoiceInterviewApi,
  endInterviewApi,
  startVoiceInterviewApi,
  submitInterviewDecisionApi,
} from '@/api'

// ===== 页面状态 =====
const jobRole = ref('目标岗位')
const questionMode = ref('balanced')
const randomLevel = ref('high')
const sessionId = ref('')
const currentRound = ref(1)
const totalRounds = ref(10)
const currentQuestion = ref('')
const currentAudioUrl = ref('')
const recognizedText = ref('')
const thinking = ref(false)
const isFinished = ref(false)
const reportLoading = ref(false)

// ===== 语音状态 =====
const isRecording = ref(false)
const hasRecorded = ref(false)
const audioBlob = ref(null)
const isPlaying = ref(false)
const audioPlayer = ref(null)

// ===== 头像 =====
const avatarSrc = ref('')

// ===== 摄像头（浮窗）=====
const cameraFrame = ref('')
const cameraMinimized = ref(false)

// ===== 情绪状态 =====
const emotionHistory = ref([])  // [{tension, smile, ts}]
const showEmotionNote = ref('')

// ===== 实时字幕 =====
const liveCaption = ref('')

// ===== 决策状态 =====
const awaitChoice = ref(false)
const checkpointReview = ref('')
const decisionOptions = ref(['end', 'continue'])
const decisionLoading = ref(false)

const avatarError = ref(false)
function onAvatarError() {
  avatarError.value = true
}

// ===== 语音录制（Web API）=====
let mediaRecorder = null
let audioChunks = []
let localStream = null  // 保留 stream 引用，停止时再释放

async function initRecorder() {
  try {
    localStream = await navigator.mediaDevices.getUserMedia({ audio: true })
    mediaRecorder = new MediaRecorder(localStream, { mimeType: 'audio/webm;codecs=opus' })
    audioChunks = []

    mediaRecorder.ondataavailable = (e) => {
      if (e.data && e.data.size > 0) {
        audioChunks.push(e.data)
      }
    }

    mediaRecorder.onstop = async () => {
      const blob = new Blob(audioChunks, { type: 'audio/webm' })
      audioBlob.value = blob
      hasRecorded.value = true
    }
  } catch (err) {
    console.warn('[voice] 麦克风授权失败:', err)
    uni.showToast({ title: '请允许麦克风权限', icon: 'none' })
  }
}

function toggleRecording() {
  if (isRecording.value) {
    stopRecording()
  } else {
    startRecording()
  }
}

async function startRecording() {
  if (!mediaRecorder) {
    await initRecorder()
    if (!mediaRecorder) return  // 权限被拒
  }
  audioChunks = []
  hasRecorded.value = false
  recognizedText.value = ''
  mediaRecorder.start()
  isRecording.value = true
}

function stopRecording() {
  if (mediaRecorder && isRecording.value) {
    mediaRecorder.stop()
    isRecording.value = false
    // 释放麦克风
    if (localStream) {
      localStream.getTracks().forEach((t) => t.stop())
      localStream = null
    }
  }
}

// ===== 情绪检测（占位）=====
function detectEmotion() {
  // 简易占位：实际接入时替换为 face-api.js / 百度 AI 等情绪识别
  // 这里模拟每 5s 随机一次 tension/smile
  const tension = Math.random() * 0.3
  const smile = Math.random() * 0.4
  const entry = { tension, smile, ts: Date.now() }
  emotionHistory.value.push(entry)
  if (emotionHistory.value.length > 20) {
    emotionHistory.value.shift()
  }
  // 计算最近一次紧张度，显示提示
  if (entry.tension > 0.5) {
    showEmotionNote.value = '你看起来有点紧张，深呼吸~'
  } else if (entry.smile > 0.4) {
    showEmotionNote.value = '保持微笑，你表现得很好！'
  } else {
    showEmotionNote.value = ''
  }
  return entry
}

// ===== 语音播放（TTS 音频）=====
async function playQuestionAudio() {
  if (!currentAudioUrl.value) return

  if (isPlaying.value) {
    audioPlayer.value?.pause()
    isPlaying.value = false
    return
  }

  try {
    const audio = new Audio(currentAudioUrl.value)
    audioPlayer.value = audio
    audio.onended = () => {
      isPlaying.value = false
    }
    audio.onerror = () => {
      isPlaying.value = false
      uni.showToast({ title: '音频播放失败', icon: 'none' })
    }
    await audio.play()
    isPlaying.value = true
  } catch (err) {
    console.warn('[voice] 音频播放失败:', err)
  }
}

async function autoPlayAudio(url) {
  if (!url) return
  try {
    const audio = new Audio(url)
    audioPlayer.value = audio
    audio.onended = () => {
      isPlaying.value = false
    }
    audio.onerror = () => {
      isPlaying.value = false
    }
    await audio.play()
    isPlaying.value = true
  } catch (err) {
    console.warn('[voice] 自动播放失败:', err)
  }
}

// ===== Base64 转换 =====
// 将 Blob 转为 base64 字符串
function blobToBase64(blob) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader()
    reader.onload = () => resolve(reader.result)
    reader.onerror = reject
    reader.readAsDataURL(blob)
  })
}

// ===== 提交语音回答 =====
// Mock STT: 把 base64 音频直接发后端，由后端做 STT
// 前端只需要把 blob 转成 base64 传给后端
async function submitVoiceAnswer() {
  if (!audioBlob.value || thinking.value || isFinished.value) return

  thinking.value = true
  stopRecording()

  try {
    const base64Audio = await blobToBase64(audioBlob.value)

    // 取最新情绪数据
    const latestEmotion = emotionHistory.value[emotionHistory.value.length - 1] || {}

    const data = await answerVoiceInterviewApi({
      sessionId: sessionId.value,
      job_role: jobRole.value,
      audio_base64: base64Audio,
      round: currentRound.value,
      question_policy: buildQuestionPolicy(),
      knowledge_scope: getKnowledgeScope(),
      asked_questions: getAskedQuestions(),
      emotion: latestEmotion,
    })

    // 显示识别出的用户语音 & 情绪提示
    recognizedText.value = data?.voice_text || ''
    if (data?.emotion_note) {
      showEmotionNote.value = data.emotion_note
    }

    // 处理回复
    handleReply(data)
  } catch (error) {
    const msg = String(error?.message || '')
    if (msg.includes('4040') || msg.includes('会话不存在')) {
      uni.showToast({ title: '会话不存在，请重新开始', icon: 'none' })
      isFinished.value = true
      return
    }
    if (msg.includes('4090')) {
      // checkpoint 状态，后端返回了点评
      const msgText = error?.message || ''
      if (msgText) {
        recognizedText.value = msgText
      }
      return
    }
    uni.showToast({ title: '提交失败，请重试', icon: 'none' })
  } finally {
    thinking.value = false
    hasRecorded.value = false
    audioBlob.value = null
  }
}

// ===== 处理回复（复用文字版逻辑）=====
function handleReply(data) {
  // checkpoint / 继续/结束 决策
  const atChoiceNode = data?.awaitChoice || data?.mustChoose || data?.phase === 'checkpoint'
  if (atChoiceNode) {
    currentRound.value = Number(data?.currentRound || data?.round || currentRound.value)
    totalRounds.value = Number(data?.totalRounds || data?.total_rounds || totalRounds.value)
    checkpointReview.value = data?.review || data?.comment || data?.feedback || data?.message || '本阶段完成'
    currentQuestion.value = ''
    currentAudioUrl.value = data?.reply_audio || ''
    awaitChoice.value = true
    decisionOptions.value = Array.isArray(data?.decisionOptions)
      ? data.decisionOptions
      : ['end', 'continue']
    return
  }

  // 下一题
  const answeredRound = Number(data?.answeredRound || data?.currentRound || currentRound.value)
  const nextQuestionRound = Number(data?.nextQuestionRound || answeredRound + 1)

  totalRounds.value = Number(data?.totalRounds || data?.total_rounds || totalRounds.value)
  currentRound.value = nextQuestionRound

  const nextQ = data?.nextQuestion || data?.question || data?.reply || ''
  currentQuestion.value = nextQ
  currentAudioUrl.value = data?.reply_audio || ''

  // 自动播放 AI 回复音频（仅在语音模式下）
  if (data?.reply_audio) {
    nextTick(() => autoPlayAudio(data.reply_audio))
  }

  if (data?.finished || data?.is_finished) {
    isFinished.value = true
  }
}

// ===== 决策（继续/结束）=====
async function submitDecision(decision) {
  if (decisionLoading.value || !sessionId.value) return
  decisionLoading.value = true
  awaitChoice.value = false

  try {
    const data = await submitInterviewDecisionApi({
      sessionId: sessionId.value,
      job_role: jobRole.value,
      decision,
      question_policy: buildQuestionPolicy(),
      knowledge_scope: getKnowledgeScope(),
      asked_questions: getAskedQuestions(),
    })

    const wait = Math.max(800, Math.min(8000, Number(data?.decisionDelayMs || 5000)))
    await sleep(wait)

    if (decision === 'end' || data?.decision === 'end') {
      isFinished.value = true
      currentQuestion.value = data?.question || data?.message || '面试已结束，正在生成报告...'
      await generateReportAndJump()
      return
    }

    // continue
    totalRounds.value = Number(data?.totalRounds || data?.total_rounds || totalRounds.value)
    currentRound.value = Number(data?.nextQuestionRound || data?.currentRound || currentRound.value) || 1
    const nextQ = data?.nextQuestion || data?.question || ''
    currentQuestion.value = nextQ
    currentAudioUrl.value = data?.reply_audio || ''
  } catch (error) {
    uni.showToast({ title: '提交失败', icon: 'none' })
  } finally {
    decisionLoading.value = false
  }
}

// ===== 启动面试 =====
// 复用 startInterviewApi，但调用 voice 版本
async function startInterview() {
  thinking.value = true
  try {
    const data = await startVoiceInterviewApi({
      job_role: jobRole.value,
      resume: getResumePayload(),
      question_policy: buildQuestionPolicy(),
      knowledge_scope: getKnowledgeScope(),
      asked_questions: [],
    })

    sessionId.value = data?.sessionId || data?.session_id || ''
    currentRound.value = Number(data?.currentRound || data?.round || 1)
    totalRounds.value = Number(data?.totalRounds || data?.total_rounds || 10)

    const firstQ = data?.question || data?.firstQuestion || `你好，欢迎参加 ${jobRole.value} 模拟面试。请先做一个简短自我介绍。`
    currentQuestion.value = firstQ
    currentAudioUrl.value = data?.question_audio || data?.welcome_audio || ''

    // 顺序播放：欢迎语 → 第一题
    if (data?.welcome_audio) {
      nextTick(() => {
        const welcomeAud = new Audio(data.welcome_audio)
        welcomeAud.onended = () => {
          if (data.question_audio) {
            autoPlayAudio(data.question_audio)
          }
        }
        welcomeAud.onerror = () => {
          // 欢迎音频失败则直接播第一题
          if (data.question_audio) autoPlayAudio(data.question_audio)
        }
        welcomeAud.play().catch(() => {
          if (data.question_audio) autoPlayAudio(data.question_audio)
        })
      })
    } else if (data?.question_audio) {
      nextTick(() => autoPlayAudio(data.question_audio))
    }

    // 初始化录音 & 摄像头（延迟到用户点击录音按钮时，避免页面加载时权限申请被拒）
    // 摄像头可由用户点击浮窗时再初始化
    // 启动情绪检测定时（模拟数据）
    setInterval(() => { detectEmotion() }, 5000)
  } catch (error) {
    currentQuestion.value = `你好，欢迎参加 ${jobRole.value} 模拟面试。请先做一个简短自我介绍。`
    uni.showToast({ title: '已进入本地模拟模式', icon: 'none' })
    setInterval(() => { detectEmotion() }, 5000)
  } finally {
    thinking.value = false
  }
}

// ===== 结束面试 =====
async function confirmEndInterview() {
  uni.showModal({
    title: '结束面试',
    content: '确认结束本次模拟面试吗？',
    confirmText: '结束',
    success: async (res) => {
      if (!res.confirm) return
      isFinished.value = true
      await generateReportAndJump()
    },
  })
}

async function generateReportAndJump() {
  if (!sessionId.value) {
    uni.redirectTo({ url: '/pages/interview/records' })
    return
  }
  reportLoading.value = true
  try {
    await endInterviewApi({ sessionId: sessionId.value, job_role: jobRole.value })
    const report = await analyzeInterviewApi({
      sessionId: sessionId.value,
      job_role: jobRole.value,
    })
    const id = report?.id || report?.reportId || report?.report_id || sessionId.value
    uni.redirectTo({ url: `/pages/interview/report?id=${encodeURIComponent(id)}` })
  } catch (error) {
    uni.showToast({ title: '生成报告失败', icon: 'none' })
    uni.redirectTo({ url: '/pages/interview/records' })
  } finally {
    reportLoading.value = false
  }
}

// ===== 工具函数 =====

function getResumePayload() {
  const draft = uni.getStorageSync('resume_edit_draft_v1')
  if (!draft || typeof draft !== 'object') return {}
  return {
    name: draft?.name || '',
    workYears: draft?.workYears || '',
    targetJobIndustry: draft?.targetJobIndustry || '',
    techStack: draft?.techStack || '',
    mastery: draft?.mastery || '',
    directions: Array.isArray(draft?.directions) ? draft.directions : [],
    projects: Array.isArray(draft?.projects) ? draft.projects : [],
  }
}

function getKnowledgeScope() {
  const role = String(jobRole.value || '').toLowerCase()
  if (role.includes('java')) return 'java'
  if (role.includes('网络')) return 'network'
  if (role.includes('大模型') || role.includes('llm')) return 'llm'
  return 'general'
}

function getAskedQuestions() {
  return [currentQuestion.value].filter(Boolean)
}

function buildQuestionPolicy() {
  const mode = ['balanced', 'project-lite', 'project-deep'].includes(questionMode.value)
    ? questionMode.value
    : 'balanced'
  const randomness = ['low', 'medium', 'high'].includes(randomLevel.value)
    ? randomLevel.value
    : 'high'
  return {
    mode,
    randomness,
    avoid_repeat: true,
    diversify_topics: true,
  }
}

function sleep(ms) {
  return new Promise((resolve) => setTimeout(resolve, ms))
}

// ===== 生命周期 =====

onLoad((options) => {
  jobRole.value = decodeURIComponent(options?.job_role || '目标岗位')
  questionMode.value = decodeURIComponent(options?.mode || 'balanced')
  randomLevel.value = decodeURIComponent(options?.rand || 'high')
  startInterview()
})

onMounted(() => {
  document.addEventListener('keydown', handleGlobalKeydown)
})

onUnmounted(() => {
  document.removeEventListener('keydown', handleGlobalKeydown)
  audioPlayer.value?.pause()
  mediaRecorder?.state === 'recording' && mediaRecorder.stop()
  mediaRecorder?.stream?.getTracks().forEach((t) => t.stop())
  stopCamera()
})

function handleGlobalKeydown(e) {
  // 空格键触发录音（方便 PC 端测试）
  if (e.code === 'Space' && !e.target?.matches?.('button, textarea, input')) {
    e.preventDefault()
    toggleRecording()
  }
}
</script>

<style scoped lang="scss">
.page {
  min-height: 100vh;
  background: linear-gradient(180deg, #101622 0%, #171f2e 100%);
  color: #e8edf7;
  display: flex;
  flex-direction: column;
}

/* ===== 顶部：面试官区域 ===== */
.top-area {
  display: flex;
  padding: 24rpx;
  gap: 20rpx;
  border-bottom: 1rpx solid rgba(255, 255, 255, 0.08);
}

.interviewer-col {
  display: flex;
  flex-direction: column;
  align-items: center;
  gap: 10rpx;
  flex-shrink: 0;
}

.avatar-wrap {
  width: 140rpx;
  height: 140rpx;
  border-radius: 50%;
  border: 3rpx solid rgba(92, 122, 176, 0.4);
  overflow: hidden;
  position: relative;
}

.avatar-img {
  width: 100%;
  height: 100%;
  background: #1a2540;
}

.avatar-wave {
  position: absolute;
  bottom: 6rpx;
  left: 50%;
  transform: translateX(-50%);
  width: 60rpx;
  height: 6rpx;
  border-radius: 999rpx;
  background: rgba(92, 122, 176, 0.4);

  &.active {
    background: rgba(46, 200, 120, 0.7);
    animation: pulse 1s infinite;
  }
}

@keyframes pulse {
  0%, 100% { opacity: 0.5; width: 60rpx; }
  50% { opacity: 1; width: 80rpx; }
}

.interviewer-name {
  font-size: 22rpx;
  color: #8ea2c8;
}

.question-col {
  flex: 1;
  display: flex;
  flex-direction: column;
  gap: 10rpx;
  min-width: 0;
}

.question-badge {
  display: flex;
  align-items: center;
  gap: 12rpx;
}

.badge-text {
  font-size: 22rpx;
  color: #9aaccc;
}

.round-tag {
  font-size: 20rpx;
  color: #5c8fd4;
  background: rgba(92, 122, 176, 0.2);
  border: 1rpx solid rgba(92, 122, 176, 0.3);
  padding: 4rpx 12rpx;
  border-radius: 999rpx;
}

.question-scroll {
  flex: 1;
  max-height: 180rpx;
  background: rgba(42, 59, 92, 0.6);
  border: 1rpx solid rgba(111, 139, 196, 0.25);
  border-radius: 14rpx;
  padding: 16rpx;
}

.question-text {
  font-size: 28rpx;
  line-height: 1.6;
  color: #deebff;
}

.play-row {
  display: flex;
  justify-content: flex-start;
}

.play-btn {
  font-size: 23rpx;
  color: #bdd4ff;
  background: rgba(42, 80, 140, 0.5);
  border: 1rpx solid rgba(92, 122, 176, 0.3);
  border-radius: 999rpx;
  padding: 8rpx 18rpx;

  &.playing {
    color: #62d4a0;
    border-color: rgba(46, 200, 120, 0.4);
  }
}

/* ===== 底部：用户区域 ===== */
.bottom-area {
  flex: 1;
  display: flex;
  padding: 24rpx;
  gap: 20rpx;
}

.camera-wrap {
  width: 240rpx;
  height: 320rpx;
  border-radius: 16rpx;
  border: 2rpx solid rgba(92, 122, 176, 0.3);
  overflow: hidden;
  position: relative;
  flex-shrink: 0;
  background: #0d1520;
}

/* ===== 摄像头浮窗 ===== */
.camera-floating {
  width: 200rpx;
  height: 280rpx;
  border-radius: 16rpx;
  border: 2rpx solid rgba(92, 122, 176, 0.4);
  overflow: hidden;
  position: relative;
  flex-shrink: 0;
  background: #0d1520;
  transition: all 0.3s;

  &.minimized {
    width: 100rpx;
    height: 100rpx;
    border-radius: 50%;
    border: 2rpx solid rgba(92, 122, 176, 0.5);
  }
}

.camera-video {
  width: 100%;
  height: 100%;
  object-fit: cover;
}

.camera-canvas {
  display: none;
}

.camera-thumb {
  width: 100%;
  height: 100%;
  object-fit: cover;
}

.camera-placeholder {
  width: 100%;
  height: 100%;
  display: flex;
  flex-direction: column;
  align-items: center;
  justify-content: center;
  gap: 8rpx;
}

.cam-icon {
  font-size: 48rpx;
}

.cam-hint {
  font-size: 18rpx;
  color: #4f627f;
}

.cam-minimize-hint {
  position: absolute;
  bottom: 6rpx;
  right: 8rpx;
  font-size: 18rpx;
  color: rgba(180, 200, 230, 0.6);
}

.camera-wave {
  position: absolute;
  bottom: 0;
  left: 0;
  right: 0;
  height: 8rpx;
  background: rgba(46, 200, 120, 0.5);

  &.recording {
    animation: recording-bar 0.8s infinite;
    background: rgba(255, 80, 80, 0.7);
  }
}

@keyframes recording-bar {
  0%, 100% { opacity: 0.4; }
  50% { opacity: 1; }
}

/* ===== 语音面板 ===== */
.voice-panel {
  flex: 1;
  display: flex;
  flex-direction: column;
  gap: 12rpx;
  min-width: 0;
}

.recognized-wrap {
  background: rgba(42, 59, 92, 0.5);
  border: 1rpx solid rgba(111, 139, 196, 0.25);
  border-radius: 12rpx;
  padding: 10rpx 14rpx;
}

/* ===== 实时字幕 ===== */
.caption-wrap {
  background: rgba(30, 40, 70, 0.6);
  border: 1rpx solid rgba(100, 150, 255, 0.2);
  border-radius: 10rpx;
  padding: 8rpx 14rpx;
}

.caption-text {
  font-size: 23rpx;
  color: #a8c8ff;
  line-height: 1.5;
  font-style: italic;
}

/* ===== 情绪提示 ===== */
.emotion-note {
  background: rgba(80, 160, 255, 0.12);
  border: 1rpx solid rgba(80, 160, 255, 0.25);
  border-radius: 10rpx;
  padding: 8rpx 14rpx;
}

.emotion-note-text {
  font-size: 22rpx;
  color: #a8d4ff;
  line-height: 1.5;
}

.recognized-wrap {
  border: 1rpx solid rgba(111, 139, 196, 0.25);
  border-radius: 12rpx;
  padding: 12rpx 16rpx;
}

.recognized-label {
  display: block;
  font-size: 20rpx;
  color: #5c8fd4;
  margin-bottom: 6rpx;
}

.recognized-text {
  font-size: 25rpx;
  color: #c5d4f0;
  line-height: 1.5;
}

.record-status {
  text-align: center;
  padding: 10rpx;
}

.status-recording {
  font-size: 25rpx;
  color: #ff6060;
  animation: blink 0.8s infinite;
}

.status-thinking {
  font-size: 25rpx;
  color: #bdd4ff;
}

.status-idle {
  font-size: 23rpx;
  color: #8ea2c8;
}

@keyframes blink {
  0%, 100% { opacity: 1; }
  50% { opacity: 0.4; }
}

.record-actions {
  display: flex;
  align-items: center;
  gap: 24rpx;
  justify-content: center;
}

.mic-wave-wrap {
  position: relative;
  width: 120rpx;
  height: 120rpx;
  display: flex;
  align-items: center;
  justify-content: center;

  &.recording .wave {
    opacity: 1;
    animation: wave-expand 1.2s infinite;
  }

  &.recording .w1 { animation-delay: 0s; }
  &.recording .w2 { animation-delay: 0.2s; }
  &.recording .w3 { animation-delay: 0.4s; }
}

.wave {
  position: absolute;
  border-radius: 50%;
  border: 3rpx solid #2b7cff;
  opacity: 0;
  transition: opacity 0.2s;
}

.w1 { width: 120rpx; height: 120rpx; }
.w2 { width: 120rpx; height: 120rpx; }
.w3 { width: 120rpx; height: 120rpx; }

@keyframes wave-expand {
  0% {
    transform: scale(1);
    opacity: 0.8;
    border-color: #2b7cff;
  }
  100% {
    transform: scale(1.8);
    opacity: 0;
    border-color: rgba(43, 127, 255, 0.3);
  }
}

.mic-btn {
  width: 120rpx;
  height: 120rpx;
  border-radius: 50%;
  background: linear-gradient(135deg, #0052d9, #2b7cff);
  border: none;
  display: flex;
  align-items: center;
  justify-content: center;
  box-shadow: 0 6rpx 20rpx rgba(0, 82, 217, 0.4);
  position: relative;
  z-index: 2;
  transition: transform 0.15s, background 0.15s;

  &:active {
    transform: scale(0.95);
  }

  &.recording {
    background: linear-gradient(135deg, #d90020, #ff4060);
    box-shadow: 0 6rpx 20rpx rgba(217, 0, 32, 0.4);
  }
}

.mic-icon {
  font-size: 52rpx;
}

.done-status {
  display: flex;
  flex-direction: column;
  align-items: center;
  gap: 10rpx;
}

.tap-hint {
  font-size: 22rpx;
  color: #8ea2c8;
  text-align: center;
  max-width: 160rpx;
}

.done-btn {
  height: 80rpx;
  line-height: 80rpx;
  border-radius: 16rpx;
  border: none;
  color: #fff;
  background: linear-gradient(135deg, #00a060, #00c878);
  font-size: 28rpx;
  padding: 0 36rpx;
  box-shadow: 0 4rpx 16rpx rgba(0, 160, 96, 0.35);

  &[disabled] {
    opacity: 0.45;
    background: #2a3a55;
    box-shadow: none;
  }
}

.end-row {
  display: flex;
  justify-content: center;
  margin-top: 8rpx;
}

.end-link {
  font-size: 23rpx;
  color: #ffb5b5;
  text-decoration: underline;
  padding: 8rpx;
}

/* ===== 决策弹窗 ===== */
.decision-overlay {
  position: fixed;
  inset: 0;
  background: rgba(8, 12, 20, 0.85);
  z-index: 100;
  display: flex;
  align-items: center;
  justify-content: center;
  padding: 40rpx;
}

.decision-card {
  width: 100%;
  max-width: 620rpx;
  background: rgba(23, 34, 54, 0.97);
  border: 1rpx solid rgba(145, 173, 223, 0.3);
  border-radius: 24rpx;
  padding: 36rpx 32rpx;
}

.decision-title {
  display: block;
  font-size: 30rpx;
  font-weight: 700;
  color: #e6f0ff;
  text-align: center;
  margin-bottom: 16rpx;
}

.decision-review {
  display: block;
  font-size: 25rpx;
  color: #bdd4ff;
  line-height: 1.6;
  margin-bottom: 16rpx;
  text-align: center;
}

.decision-hint {
  display: block;
  font-size: 23rpx;
  color: #8ea2c8;
  text-align: center;
  margin-bottom: 20rpx;
}

.decision-btns {
  display: flex;
  flex-direction: column;
  gap: 16rpx;
}

.btn-continue,
.btn-end {
  height: 84rpx;
  line-height: 84rpx;
  border-radius: 14rpx;
  border: none;
  font-size: 27rpx;

  &[disabled] {
    opacity: 0.5;
  }
}

.btn-continue {
  color: #fff;
  background: linear-gradient(135deg, #0052d9, #2b7cff);
}

.btn-end {
  color: #d9e7ff;
  background: rgba(93, 126, 184, 0.3);
  border: 1rpx solid rgba(150, 178, 227, 0.3);
}
</style>
