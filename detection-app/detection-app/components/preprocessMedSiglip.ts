import * as ImageManipulator from 'expo-image-manipulator';
import { MODEL_IMG_SIZE } from '@/constants/MedSiglip';

// Matches google/medsiglip-448's SiglipImageProcessor: resize to 448x448, rescale 1/255, then
// normalize with mean=0.5/std=0.5 per channel => x/127.5 - 1. Output layout is NCHW
// [1,3,448,448] (channel-first), matching the exported combined model's input tensor shape.
export async function preprocessImageMedSiglip(uri: string): Promise<Float32Array> {
  const resized = await ImageManipulator.manipulateAsync(
    uri,
    [{ resize: { width: MODEL_IMG_SIZE, height: MODEL_IMG_SIZE } }],
    { format: ImageManipulator.SaveFormat.PNG, base64: true }
  );

  const base64 = resized.base64!;
  const rawBinary = atob(base64);
  const rgbaArray = new Uint8Array(rawBinary.length);
  for (let i = 0; i < rawBinary.length; i++) {
    rgbaArray[i] = rawBinary.charCodeAt(i);
  }

  const pixelCount = MODEL_IMG_SIZE * MODEL_IMG_SIZE;
  const chw = new Float32Array(pixelCount * 3);
  const rPlane = 0;
  const gPlane = pixelCount;
  const bPlane = pixelCount * 2;

  for (let px = 0, raw = 0; px < pixelCount; px++, raw += 4) {
    chw[rPlane + px] = rgbaArray[raw] / 127.5 - 1;
    chw[gPlane + px] = rgbaArray[raw + 1] / 127.5 - 1;
    chw[bPlane + px] = rgbaArray[raw + 2] / 127.5 - 1;
  }

  return chw;
}
