/**
 * Application entry point mounting the Vue 3 + Pinia inspector shell over the
 * full-viewport WebGPU ReSTIR PT canvas.
 */
import { createPinia } from 'pinia';
import { createApp } from 'vue';
import App from './ui/App.vue';
import './ui/styles/main.css';

const app = createApp(App);
app.use(createPinia());
app.mount('#app');
