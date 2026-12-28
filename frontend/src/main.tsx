import { MotionConfig } from 'motion/react'
import { StrictMode } from 'react'
import { createRoot } from 'react-dom/client'
import { BrowserRouter } from 'react-router-dom'
import App from './App'
import { PlatformProvider } from './lib/api'
import './styles.css'

createRoot(document.getElementById('root')!).render(
  <StrictMode>
    <MotionConfig reducedMotion="user">
      <BrowserRouter>
        <PlatformProvider>
          <App />
        </PlatformProvider>
      </BrowserRouter>
    </MotionConfig>
  </StrictMode>,
)
