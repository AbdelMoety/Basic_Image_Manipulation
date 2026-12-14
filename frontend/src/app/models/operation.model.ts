export interface CvOperation {
  id: string;
  label: string;
  group: string;
}

export interface ProcessResult {
  error?: string;
  info?: string;
  uploaded_image?: string;
  processed_image?: string;
  uploaded_image_2?: string;
  chain_code?: string;
  stats?: { perimeter: number; area: number; iterations?: number; points: number };
}

export interface ProcessParams {
  filter_type: string;
  convert_gray: boolean;
  harris_k: number;
  harris_thresh: number;
  cl_k: number;
  cl_linkage: string;
  cl_quantile: number;
  cl_width: number;
  lm_thresh: number;
  corner_sigma: number;
  corner_radius: number;
  corner_max_size: number;
  kernel_size: number;
  sigma: number;
  hough_thresh: number;
  draw_on_image:boolean;
  circle_r_min: number;
  circle_r_max: number;
  circle_ratio: number;
  circle_min_dist: number;
  circle_max: number;
  ellipse_a_min: number;
  ellipse_a_max: number;
  ellipse_b_min: number;
  ellipse_votes: number;
  ellipse_support: number;
  ellipse_max: number;
  canny_low: number;
  canny_high: number;
  thresh_val: number;
  iter_diff: number;
  local_win: number;
  local_c: number;
  spec_classes: number;
  noise_mean: number;
  noise_sigma: number;
  sp_amount: number;
  sp_salt_ratio: number;
  uniform_low: number;
  uniform_high: number;
  cutoff_low: number;
  cutoff_high: number;
  alpha: number;
  beta: number;
  snake_points: number;
  snake_alpha: number;
  snake_beta: number;
  snake_gamma: number;
  snake_iters: number;
  snake_radius: number;
  snake_sync: boolean;
  sift_ratio: number;
  sift_contrast: number;
  sift_edge_ratio: number;
  sift_max_size: number;
  sift_draw: number;
  seg_k: number;
  seg_space: string;
  seg_spatial: number;
  seg_max_size: number;
  rg_thresh: number;
  rg_criterion: string;
  rg_connectivity: number;
  rg_min_pct: number;
  face_scale: number;
  face_neighbors: number;
  face_min_size: number;
  face_equalize: boolean;
  face_profile: boolean;
  face_rec_threshold: number;
}

/** The two output windows. */
export type WindowKey = 'out1' | 'out2';

/** One finished run, kept in the session history. */
export interface RunEntry {
  id: string;
  title: string;
  opId: string;
  /** Path/URL returned by the backend (pass through mediaUrl() before use). */
  url: string;
  /** Charts and figures (histograms, SIFT views) can be viewed but not fed back in as an input image. */
  isChart: boolean;
}

/** What an output window is currently showing. */
export interface WindowView {
  url: string | null;
  label: string;
  empty: string;
  run: RunEntry | null;
}