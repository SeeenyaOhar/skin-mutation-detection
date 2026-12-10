# Detection app

Expo RN app: on-device MedSigLIP-448 skin-lesion classifier + LUPI cross-modal-disagreement
abstention + attention heatmap. See `thesis/` for the research this is built from.

## Required: serve the model file first

The MedSigLIP+LUPI model (`thesis/export_mobile/medsiglip_lupi_edge.tflite`, ~1.7GB fp32)
is too big to bundle into the app, so it's loaded over HTTP at runtime instead of via
`require(...)`. The app won't load any model until this server is running and reachable.

1. Laptop and phone must be on the **same Wi-Fi/LAN**.
2. On the laptop, serve the model file:

   ```bash
   cd thesis/export_mobile
   python3 -m http.server 8787 --bind 0.0.0.0
   ```

3. Find the laptop's LAN IP:

   ```bash
   ipconfig getifaddr en0
   ```

4. Open `constants/MedSiglip.ts` and set `MODEL_URL` to that IP:

   ```ts
   export const MODEL_URL = 'http://<laptop-lan-ip>:8787/medsiglip_lupi_edge.tflite';
   ```

   Re-set this every time the laptop's LAN IP changes (new network, DHCP renewal, etc).

5. Confirm it's reachable from the phone's browser before running the app:
   `http://<laptop-lan-ip>:8787/medsiglip_lupi_edge.tflite` should start downloading a huge file.

If this model file doesn't exist yet, rebuild it:

```bash
cd thesis/export_mobile
HF_TOKEN=<hf token with access to google/medsiglip-448> ./.venv/bin/python3 build_combined_model.py   # sanity check
HF_TOKEN=<hf token> ./.venv/bin/python3 export_onnx.py                                                 # -> medsiglip_lupi.onnx
./.venv/bin/python3 - <<'EOF'
import torch, litert_torch
from build_combined_model import build
m = build()
x = (torch.zeros(1, 3, 448, 448, dtype=torch.float32),)
litert_torch.convert(m, x).export("medsiglip_lupi_edge.tflite")
EOF
```

## Native build required (not Expo Go)

`react-native-fast-tflite` and `react-native-vision-camera` need native modules Expo Go
doesn't ship. Use a dev client / native build, not `npx expo start` + Expo Go.

## Get started

1. Install dependencies

   ```bash
   npm install
   ```

2. Build and run the native dev client on your device (physical device recommended --
   camera + on-device inference don't work in a simulator the way they do on real hardware):

   ```bash
   npx expo run:ios      # or
   npx expo run:android
   ```

3. For subsequent runs, once the dev client is installed on the device, just start Metro:

   ```bash
   npx expo start --dev-client
   ```

Options also available (see links below):

- [development build](https://docs.expo.dev/develop/development-builds/introduction/)
- [Android emulator](https://docs.expo.dev/workflow/android-studio-emulator/)
- [iOS simulator](https://docs.expo.dev/workflow/ios-simulator/)
- [Expo Go](https://expo.dev/go), a limited sandbox for trying out app development with Expo

You can start developing by editing the files inside the **app** directory. This project uses [file-based routing](https://docs.expo.dev/router/introduction).

## Get a fresh project

When you're ready, run:

```bash
npm run reset-project
```

This command will move the starter code to the **app-example** directory and create a blank **app** directory where you can start developing.

## Learn more

To learn more about developing your project with Expo, look at the following resources:

- [Expo documentation](https://docs.expo.dev/): Learn fundamentals, or go into advanced topics with our [guides](https://docs.expo.dev/guides).
- [Learn Expo tutorial](https://docs.expo.dev/tutorial/introduction/): Follow a step-by-step tutorial where you'll create a project that runs on Android, iOS, and the web.

## Join the community

Join our community of developers creating universal apps.

- [Expo on GitHub](https://github.com/expo/expo): View our open source platform and contribute.
- [Discord community](https://chat.expo.dev): Chat with Expo users and ask questions.
