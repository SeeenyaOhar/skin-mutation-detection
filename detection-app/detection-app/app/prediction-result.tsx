import React, { useEffect, useState } from 'react';
import { View, Text, Image, ActivityIndicator, TouchableOpacity, StyleSheet, Dimensions } from 'react-native';
import { useRouter, useLocalSearchParams } from 'expo-router';
import { preprocessImageMedSiglip } from '@/components/preprocessMedSiglip';
import { useTfModel } from '@/components/ModelContext';
import AttentionHeatmap from '@/components/AttentionHeatmap';
import {
  MS_LABELS,
  MS_LABELS_UA,
  IS_MALIGNANT,
  LUPI_THRESHOLD,
  LUPI_OPERATING_POINT,
} from '@/constants/MedSiglip';

const PREVIEW_SIZE = Math.min(Dimensions.get('window').width, 420);

type Outcome =
  | { kind: 'classified'; label: string; labelUa: string; confidence: number; malignant: boolean }
  | { kind: 'abstained' };

export default function PredictionResultScreen() {
  const router = useRouter();
  const { photoUri } = useLocalSearchParams();

  const [predicting, setPredicting] = useState(false);
  const [outcome, setOutcome] = useState<Outcome | null>(null);
  const [lupiScore, setLupiScore] = useState<number | null>(null);
  const [attnMap, setAttnMap] = useState<Float32Array | null>(null);
  const [error, setError] = useState<string | null>(null);
  const { model, loading: loadingModel, error: modelError } = useTfModel();

  useEffect(() => {
    async function runPrediction() {
      if (!model || !photoUri) return;

      setPredicting(true);
      setError(null);
      try {
        const input = await preprocessImageMedSiglip(photoUri as string);
        const [probs, lupi, attn] = await model.run([input]);

        const score = (lupi as Float32Array)[0];
        setLupiScore(score);
        setAttnMap(Float32Array.from(attn as Float32Array));

        if (score >= LUPI_THRESHOLD) {
          // High clinical/dermoscopic disagreement risk -> abstain, ask for a retake
          // (dermoscopic-quality close-up) instead of trusting the clinical-photo-only call.
          setOutcome({ kind: 'abstained' });
        } else {
          const scores = probs as Float32Array;
          let maxIndex = 0;
          for (let i = 1; i < scores.length; i++) {
            if (scores[i] > scores[maxIndex]) maxIndex = i;
          }
          const label = MS_LABELS[maxIndex];
          setOutcome({
            kind: 'classified',
            label,
            labelUa: MS_LABELS_UA[label],
            confidence: scores[maxIndex],
            malignant: IS_MALIGNANT[label],
          });
        }
      } catch (err) {
        console.error('Failed to run prediction:', err);
        setError(String(err));
      } finally {
        setPredicting(false);
      }
    }

    runPrediction();
  }, [model, photoUri]);

  return (
    <View style={styles.container}>
      {photoUri && (
        <View style={{ width: PREVIEW_SIZE, height: PREVIEW_SIZE, alignSelf: 'center', marginTop: 60 }}>
          <Image
            source={{ uri: photoUri as string }}
            style={{ width: PREVIEW_SIZE, height: PREVIEW_SIZE, borderRadius: 12 }}
            resizeMode="cover"
          />
          {attnMap && outcome?.kind === 'classified' && (
            <AttentionHeatmap attnMap={attnMap} size={PREVIEW_SIZE} />
          )}
        </View>
      )}

      {(loadingModel || predicting) && (
        <ActivityIndicator size="large" color="#007AFF" style={styles.indicator} />
      )}

      {modelError && (
        <Text style={styles.errorText}>Модель не завантажилась: {modelError.message}</Text>
      )}
      {error && <Text style={styles.errorText}>Помилка прогнозу: {error}</Text>}

      {!loadingModel && !predicting && outcome && (
        <View style={styles.resultContainer}>
          {outcome.kind === 'abstained' ? (
            <>
              <Text style={styles.label}>Знімок непевний -- потрібне повторне фото</Text>
              <Text style={styles.recommendation}>
                Клінічне й дермоскопічне зображення, ймовірно, розійшлись би в оцінці цього
                ураження. Зробіть повторний знімок зблизька, за кращого освітлення, або
                зверніться до дерматолога.
              </Text>
              <Text style={styles.footnote}>
                сигнал відмови LUPI={lupiScore?.toFixed(3)} (поріг={LUPI_THRESHOLD}) --
                бюджет відмови {Math.round(LUPI_OPERATING_POINT.abstainBudget * 100)}%,
                sensitivity={LUPI_OPERATING_POINT.sensitivity}, specificity=
                {LUPI_OPERATING_POINT.specificity}, F1={LUPI_OPERATING_POINT.f1}
              </Text>
            </>
          ) : (
            <>
              <Text style={styles.label}>Було виявлено ознаки {outcome.labelUa}</Text>
              <Text style={styles.confidence}>впевненість: {(outcome.confidence * 100).toFixed(1)}%</Text>
              {outcome.malignant ? (
                <Text style={styles.recommendation}>Рекомендуємо звернутися до дерматолога</Text>
              ) : (
                <Text style={styles.recommendation}>Не потребує термінового звернення до лікаря</Text>
              )}
              <Text style={styles.footnote}>сигнал відмови LUPI={lupiScore?.toFixed(3)} (поріг={LUPI_THRESHOLD})</Text>
            </>
          )}
        </View>
      )}

      <TouchableOpacity style={styles.button} onPress={() => router.back()}>
        <Text style={styles.buttonText}>Повернутися до камери</Text>
      </TouchableOpacity>
    </View>
  );
}

const styles = StyleSheet.create({
  container: {
    flex: 1,
    backgroundColor: '#000',
  },
  indicator: {
    marginTop: 40,
  },
  resultContainer: {
    marginTop: 24,
    marginHorizontal: 20,
    alignItems: 'center',
    backgroundColor: 'rgba(0,0,0,0.5)',
    paddingHorizontal: 20,
    paddingVertical: 12,
    borderRadius: 10,
  },
  label: {
    fontSize: 24,
    fontWeight: 'bold',
    color: '#fff',
    marginBottom: 6,
    textAlign: 'center',
  },
  confidence: {
    fontSize: 18,
    color: '#ddd',
  },
  button: {
    position: 'absolute',
    bottom: 30,
    alignSelf: 'center',
    backgroundColor: '#007AFF',
    paddingVertical: 14,
    paddingHorizontal: 32,
    borderRadius: 10,
  },
  buttonText: {
    color: 'white',
    fontSize: 18,
  },
  recommendation: {
    fontSize: 16,
    color: 'orange',
    marginTop: 10,
    textAlign: 'center',
  },
  footnote: {
    fontSize: 12,
    color: '#999',
    marginTop: 10,
    textAlign: 'center',
  },
  errorText: {
    color: '#ff6b6b',
    textAlign: 'center',
    marginTop: 20,
    marginHorizontal: 16,
  },
});
