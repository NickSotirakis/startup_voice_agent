// Lints the frontend (static/*.js): plain browser scripts, no build step.
import js from "@eslint/js";
import globals from "globals";

export default [
  js.configs.recommended,
  {
    files: ["static/**/*.js"],
    languageOptions: {
      ecmaVersion: 2023,
      sourceType: "script",
      globals: { ...globals.browser },
    },
    rules: {
      eqeqeq: ["error", "always", { null: "ignore" }],  // "x != null" checks null and undefined at once
      "no-var": "error",
      "prefer-const": "error",
      "no-unused-vars": ["error", { args: "after-used", argsIgnorePattern: "^_", caughtErrors: "none" }],
    },
  },
  {
    // AudioWorklet: runs in its own global scope
    files: ["static/capture-worklet.js"],
    languageOptions: { globals: { ...globals.audioWorklet } },
  },
];
