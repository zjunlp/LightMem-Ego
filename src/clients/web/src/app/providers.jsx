import ThemeProvider from '../components/ThemeProvider.jsx'
import { AdminModeProvider } from '../components/AdminMode.jsx'

export default function Providers({ children }) {
  return <ThemeProvider><AdminModeProvider>{children}</AdminModeProvider></ThemeProvider>
}
