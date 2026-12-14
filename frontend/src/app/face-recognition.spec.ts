import { TestBed } from '@angular/core/testing';
import { provideHttpClient } from '@angular/common/http';
import { HttpTestingController, provideHttpClientTesting } from '@angular/common/http/testing';

import { AppComponent } from './app.component';

const ID = 'a'.repeat(32);
const tick = () => new Promise<void>((r) => setTimeout(r));

// Runner-agnostic on purpose (no runner-specific mocking APIs), like app.component.spec.ts.
type UrlApi = { createObjectURL?: unknown; revokeObjectURL?: unknown };

describe('AppComponent - face recognition (PCA / Eigenfaces)', () => {
  let httpMock: HttpTestingController;
  let app: AppComponent;
  const urlApi = URL as unknown as UrlApi;
  const original = { create: urlApi.createObjectURL, revoke: urlApi.revokeObjectURL };

  beforeEach(async () => {
    await TestBed.configureTestingModule({
      imports: [AppComponent],
      providers: [provideHttpClient(), provideHttpClientTesting()],
    }).compileComponents();
    urlApi.createObjectURL = () => 'blob:preview';
    urlApi.revokeObjectURL = () => undefined;
    httpMock = TestBed.inject(HttpTestingController);
    const fixture = TestBed.createComponent(AppComponent);
    app = fixture.componentInstance;
    fixture.detectChanges();
    httpMock.expectOne('/api/operations/').flush({ operations: [] });
  });

  afterEach(() => {
    urlApi.createObjectURL = original.create;
    urlApi.revokeObjectURL = original.revoke;
  });

  const ready = (op: string) => {
    const file = new File([new Uint8Array([1, 2, 3])], 'face.png', { type: 'image/png' });
    app.onPrimarySelected({ target: { files: [file] } } as unknown as Event);
    httpMock.expectOne('/api/upload/').flush({ image_id: ID, url: '/media/src.png' });
    app.selectedOperation = op;
    app.onOperationChange();
  };

  it('shows the threshold only for recognition and hides the gray toggle for both operations', () => {
    const expected: Record<string, [boolean, boolean, boolean]> = {
      // op: [showFaceRec, showFaceRecThreshold, showGrayToggle]
      face_recognize: [true, true, false],
      eigenfaces_view: [true, false, false],
      face_detect: [false, false, false],
      sobel: [false, false, true],
    };
    for (const [op, [rec, thr, gray]] of Object.entries(expected)) {
      app.selectedOperation = op;
      app.onOperationChange();
      expect([app.showFaceRec, app.showFaceRecThreshold, app.showGrayToggle]).toEqual([rec, thr, gray]);
    }
  });

  it('has the notebook default threshold', () => {
    expect(app.params.face_rec_threshold).toBe(10);
  });

  it('sends the threshold and treats the result as a figure', async () => {
    ready('face_recognize');
    app.params.face_rec_threshold = 12.5;
    const done = app.process();
    await tick();
    const req = httpMock.expectOne('/api/process/');
    const body = req.request.body as FormData;
    expect(body.get('filter_type')).toBe('face_recognize');
    expect(body.get('image_id')).toBe(ID);
    expect(body.get('face_rec_threshold')).toBe('12.5');
    req.flush({ processed_image: '/media/out.png', info: 'ok' });
    await done;
    expect(app.runs[0].isChart).toBe(true);
    expect(app.canFurther(app.runs[0])).toBe(false);
  });
});
