import type { VisualizationKind, VisualizationPayload } from '../telemetry/types';

/** Deterministic, stateless-per-step sequence of synthetic telemetry payloads. */
export interface FixtureSequence<TPayload extends VisualizationPayload = VisualizationPayload> {
  readonly id: string;
  readonly label: string;
  readonly kind: VisualizationKind;
  readonly stepCount: number;
  getStep(stepIndex: number): TPayload;
}
