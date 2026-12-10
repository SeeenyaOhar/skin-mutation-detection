// components/ModelContext.tsx
import React, { createContext, useContext, useEffect, useState } from 'react';
import { loadTensorflowModel, TensorflowModel } from 'react-native-fast-tflite';
import { MODEL_URL } from '@/constants/MedSiglip';

interface TfModelContextType {
  model: TensorflowModel | null;
  loading: boolean;
  error: Error | null;
}

const TfModelContext = createContext<TfModelContextType>({
  model: null,
  loading: true,
  error: null,
});

export const useTfModel = () => useContext(TfModelContext);

export const ModelProvider: React.FC<{ children: React.ReactNode }> = ({ children }) => {
  const [model, setModel] = useState<TensorflowModel | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<Error | null>(null);

  useEffect(() => {
    let cancelled = false;
    const loadModel = async () => {
      try {
        const m = await loadTensorflowModel({ url: MODEL_URL }, 'default');
        if (!cancelled) setModel(m);
      } catch (e) {
        console.log('[MedSigLIP LOADING ERROR]', e);
        if (!cancelled) setError(e as Error);
      } finally {
        if (!cancelled) setLoading(false);
      }
    };

    loadModel();
    return () => {
      cancelled = true;
    };
  }, []);

  return (
    <TfModelContext.Provider value={{ model, loading, error }}>
      {children}
    </TfModelContext.Provider>
  );
};
