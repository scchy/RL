import DefaultTheme from 'vitepress/theme'
import DiagramView from './DiagramView.vue'
import './style.css'

export default {
  extends: DefaultTheme,
  enhanceApp({ app }) {
    app.component('DiagramView', DiagramView)
  }
}
