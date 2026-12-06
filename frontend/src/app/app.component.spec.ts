import { ChangeDetectorRef } from '@angular/core';
import { TestBed } from '@angular/core/testing';
import { provideHttpClient } from '@angular/common/http';
import { HttpTestingController, provideHttpClientTesting } from '@angular/common/http/testing';

import { AppComponent } from './app.component';

const ID = 'a'.repeat(32);
const tick = () => new Promise<void>((r) => setTimeout(r));

// Runner-agnostic on purpose (no runner-specific mocking APIs): works with Karma+Jasmine, Jest and Vitest.
type UrlApi = { createObjectURL?: unknown; revokeObjectURL?: unknown };

describe('AppComponent', () => {
  beforeEach(async () => {
    await TestBed.configureTestingModule({
      imports: [AppComponent],
      providers: [provideHttpClient(), provideHttpClientTesting()],
    }).compileComponents();
  });

  it('should create the app', () => {
    const fixture = TestBed.createComponent(AppComponent);
    const app = fixture.componentInstance;
    expect(app).toBeTruthy();
  });

  it('loads operations on init', () => {
    const httpMock = TestBed.inject(HttpTestingController);
    const fixture = TestBed.createComponent(AppComponent);
    fixture.detectChanges();

    const req = httpMock.expectOne('/api/operations/');
    expect(req.request.method).toBe('GET');
    req.flush({ operations: [] });
    httpMock.verify();
  });

  it('shows the SIFT operations as their own section of the Operation dropdown', () => {
    const httpMock = TestBed.inject(HttpTestingController);
    const fixture = TestBed.createComponent(AppComponent);
    fixture.detectChanges();
    httpMock.expectOne('/api/operations/').flush({
      operations: [
        { id: 'sobel', label: 'Sobel Edge Detection', group: 'Edge Detection' },
        { id: 'sift_keypoints', label: 'SIFT Keypoints (Scale & Orientation)', group: 'Feature Matching (SIFT)' },
        { id: 'sift_match_ssd', label: 'SIFT Feature Matching (SSD)', group: 'Feature Matching (SIFT)' },
      ],
    });
    // The list arrives in an HTTP callback; mark the view dirty so this also passes without zone.js.
    fixture.componentRef.injector.get(ChangeDetectorRef).markForCheck();
    fixture.detectChanges();

    const groups = Array.from(fixture.nativeElement.querySelectorAll('optgroup')) as HTMLOptGroupElement[];
    expect(groups.map((g) => g.label)).toEqual(['Edge Detection', 'Feature Matching (SIFT)']);
    expect(Array.from(groups[1].querySelectorAll('option')).map((o) => (o as HTMLOptionElement).value)).toEqual([
      'sift_keypoints',
      'sift_match_ssd',
    ]);
    httpMock.verify();
  });

  describe('upload once, process many', () => {
    let httpMock: HttpTestingController;
    let app: AppComponent;

    afterEach(() => {
      urlApi.createObjectURL = original.create;
      urlApi.revokeObjectURL = original.revoke;
      console.warn = originalWarn;
    });

    const pick = (name = 'photo.png') => {
      const file = new File([new Uint8Array([1, 2, 3])], name, { type: 'image/png' });
      app.onPrimarySelected({ target: { files: [file] } } as unknown as Event);
      return file;
    };

    const urlApi = URL as unknown as UrlApi;
    const original = { create: urlApi.createObjectURL, revoke: urlApi.revokeObjectURL };
    const originalWarn = console.warn;

    beforeEach(() => {
      urlApi.createObjectURL = () => 'blob:preview'; // missing in some test DOMs
      urlApi.revokeObjectURL = () => undefined;
      httpMock = TestBed.inject(HttpTestingController);
      const fixture = TestBed.createComponent(AppComponent);
      app = fixture.componentInstance;
      fixture.detectChanges();
      httpMock.expectOne('/api/operations/').flush({ operations: [] });
    });

    it('uploads on selection, then sends only image_id with every operation', async () => {
      pick();
      httpMock.expectOne('/api/upload/').flush({ image_id: ID, url: '/media/src.png' });

      for (const op of ['sobel', 'manual_canny', 'gaussian']) {
        app.selectedOperation = op;
        app.onOperationChange();
        const done = app.process();
        await tick();
        const req = httpMock.expectOne('/api/process/');
        const body = req.request.body as FormData;
        expect(body.get('image_id')).toBe(ID);
        expect(body.get('image')).toBeNull();
        expect(body.get('filter_type')).toBe(op);
        req.flush({ processed_image: '/media/out.png', info: 'ok' });
        await done;
      }
      httpMock.expectNone('/api/upload/'); // never uploaded again
      httpMock.verify();
    });

    it('sends the detections list for Manual Canny + Hough shapes', async () => {
      pick();
      httpMock.expectOne('/api/upload/').flush({ image_id: ID, url: '/media/src.png' });
      app.selectedOperation = 'manual_canny';
      app.onOperationChange();
      app.detectLines = true;
      app.detectEllipses = true;
      const done = app.process();
      await tick();
      const req = httpMock.expectOne('/api/process/');
      expect((req.request.body as FormData).get('detections')).toBe('lines,ellipses');
      req.flush({ processed_image: '/media/out.png' });
      await done;
    });

    it('waits for an upload that is still running instead of uploading twice', async () => {
      pick();
      const upload = httpMock.expectOne('/api/upload/'); // not flushed yet
      const done = app.process();
      await tick();
      httpMock.expectNone('/api/process/');               // held back until the upload finishes
      upload.flush({ image_id: ID, url: '/media/src.png' });
      await tick();
      const req = httpMock.expectOne('/api/process/');
      expect((req.request.body as FormData).get('image_id')).toBe(ID);
      req.flush({ processed_image: '/media/out.png' });
      await done;
    });

    it('falls back to sending the file if the upload endpoint fails', async () => {
      console.warn = () => undefined; // the component logs a warning when an upload fails
      const file = pick();
      httpMock.expectOne('/api/upload/').flush('nope', { status: 404, statusText: 'Not Found' });
      const done = app.process();
      await tick();
      const req = httpMock.expectOne('/api/process/');
      const body = req.request.body as FormData;
      expect(body.get('image_id')).toBeNull();
      expect((body.get('image') as File).name).toBe(file.name);
      req.flush({ processed_image: '/media/out.png' });
      await done;
    });

    it('uploads again when a different file is picked', async () => {
      pick('one.png');
      httpMock.expectOne('/api/upload/').flush({ image_id: ID, url: '/media/1.png' });
      pick('two.png');
      httpMock.expectOne('/api/upload/').flush({ image_id: 'b'.repeat(32), url: '/media/2.png' });
      const done = app.process();
      await tick();
      const req = httpMock.expectOne('/api/process/');
      expect((req.request.body as FormData).get('image_id')).toBe('b'.repeat(32));
      req.flush({ processed_image: '/media/out.png' });
      await done;
    });

    describe('corner detection (Harris / lambda-minus)', () => {
      it('shows the right controls and hides the gray toggle', () => {
        app.selectedOperation = 'harris';
        app.onOperationChange();
        expect(app.showCorner).toBe(true);
        expect(app.showHarris).toBe(true);
        expect(app.showLambdaMinus).toBe(false);
        expect(app.showGrayToggle).toBe(false);
        app.selectedOperation = 'lambda_minus';
        expect(app.showHarris).toBe(false);
        expect(app.showLambdaMinus).toBe(true);
        app.selectedOperation = 'sobel';
        expect(app.showCorner).toBe(false);
      });

      it('has the notebook defaults', () => {
        expect(app.params.harris_k).toBe(0.04);
        expect(app.params.harris_thresh).toBe(0.01);
        expect(app.params.lm_thresh).toBe(0.1);
        expect(app.params.corner_sigma).toBe(1.5);
        expect(app.params.corner_radius).toBe(5);
      });
    });

    describe('SIFT feature matching section', () => {
      const pickSecond = (name = 'second.png') => {
        const file = new File([new Uint8Array([4, 5, 6])], name, { type: 'image/png' });
        app.onSecondarySelected({ target: { files: [file] } } as unknown as Event);
        return file;
      };
      const ID2 = 'b'.repeat(32);

      it('asks for Image 2 only for the matching operations', () => {
        for (const [op, needs] of [
          ['sift_match_ssd', true],
          ['sift_match_ncc', true],
          ['sift_keypoints', false],
          ['sift_scale_space', false],
          ['sobel', false],
        ] as const) {
          app.selectedOperation = op;
          app.onOperationChange();
          expect(app.showImage2).toBe(needs);
        }
        app.selectedOperation = 'sift_match_ssd';
        expect(app.image2Label).toBe('Image 2 (to match)');
        app.selectedOperation = 'hybrid';
        expect(app.image2Label).toBe('Image 2 (hybrid)');
      });

      it('hides the manual grayscale toggle (SIFT converts on the server)', () => {
        app.selectedOperation = 'sift_keypoints';
        expect(app.showGrayToggle).toBe(false);
      });

      it('does not call the backend when matching without a second image', async () => {
        pick();
        httpMock.expectOne('/api/upload/').flush({ image_id: ID, url: '/media/src.png' });
        app.selectedOperation = 'sift_match_ncc';
        app.onOperationChange();
        await app.process();
        expect(app.error).toContain('second image');
        httpMock.expectNone('/api/process/');
      });

      it('sends both image ids and the SIFT settings for matching', async () => {
        pick();
        httpMock.expectOne('/api/upload/').flush({ image_id: ID, url: '/media/src.png' });
        pickSecond();
        httpMock.expectOne('/api/upload/').flush({ image_id: ID2, url: '/media/second.png' });
        app.selectedOperation = 'sift_match_ssd';
        app.onOperationChange();
        app.params.sift_ratio = 0.7;
        app.params.sift_draw = 25;
        const done = app.process();
        await tick();
        const req = httpMock.expectOne('/api/process/');
        const body = req.request.body as FormData;
        expect(body.get('filter_type')).toBe('sift_match_ssd');
        expect(body.get('image_id')).toBe(ID);
        expect(body.get('image_2_id')).toBe(ID2);
        expect(body.get('sift_ratio')).toBe('0.7');
        expect(body.get('sift_draw')).toBe('25');
        expect(body.get('sift_contrast')).toBe('0.01');
        expect(body.get('sift_max_size')).toBe('400');
        req.flush({ processed_image: '/media/out.png', info: 'ok' });
        await done;
      });

      it('treats SIFT results as figures that cannot be fed back in as the input', async () => {
        pick();
        httpMock.expectOne('/api/upload/').flush({ image_id: ID, url: '/media/src.png' });
        app.selectedOperation = 'sift_keypoints';
        app.onOperationChange();
        const done = app.process();
        await tick();
        httpMock.expectOne('/api/process/').flush({ processed_image: '/media/out.png' });
        await done;
        expect(app.runs[0].isChart).toBe(true);
        expect(app.canFurther(app.runs[0])).toBe(false);

        // ...while an ordinary operation's result still can be
        app.selectedOperation = 'sobel';
        app.onOperationChange();
        const done2 = app.process();
        await tick();
        httpMock.expectOne('/api/process/').flush({ processed_image: '/media/out2.png' });
        await done2;
        expect(app.runs[0].isChart).toBe(false);
        expect(app.canFurther(app.runs[0])).toBe(true);
      });
    });

    describe('notebook thresholding (Otsu, spectral, local mean)', () => {
      const ready = async (op: string) => {
        pick();
        httpMock.expectOne('/api/upload/').flush({ image_id: ID, url: '/media/src.png' });
        app.selectedOperation = op;
        app.onOperationChange();
      };

      it('shows the class count only for spectral thresholding and window/C for both local thresholds', () => {
        const expected: Record<string, [boolean, boolean]> = {
          // op: [showSpectral, showLocal]
          otsu_threshold: [false, false],
          spectral_threshold: [true, false],
          local_threshold: [false, true],
          local_threshold_mean: [false, true],
          sobel: [false, false],
        };
        for (const [op, [spectral, local]] of Object.entries(expected)) {
          app.selectedOperation = op;
          app.onOperationChange();
          expect([app.showSpectral, app.showLocal]).toEqual([spectral, local]);
        }
      });

      it('sends the number of classes and treats the Otsu / spectral result as a figure', async () => {
        await ready('spectral_threshold');
        app.params.spec_classes = 4;
        const done = app.process();
        await tick();
        const req = httpMock.expectOne('/api/process/');
        const body = req.request.body as FormData;
        expect(body.get('filter_type')).toBe('spectral_threshold');
        expect(body.get('spec_classes')).toBe('4');
        req.flush({ processed_image: '/media/out.png', info: 'ok' });
        await done;
        expect(app.runs[0].isChart).toBe(true);
      });

      it('sends window size and C for the local mean threshold and keeps the result reusable', async () => {
        await ready('local_threshold_mean');
        app.params.local_win = 31;
        app.params.local_c = -5;
        const done = app.process();
        await tick();
        const req = httpMock.expectOne('/api/process/');
        const body = req.request.body as FormData;
        expect(body.get('filter_type')).toBe('local_threshold_mean');
        expect(body.get('local_win')).toBe('31');
        expect(body.get('local_c')).toBe('-5');
        req.flush({ processed_image: '/media/out.png', info: 'ok' });
        await done;
        expect(app.runs[0].isChart).toBe(false);
      });
    });

    describe('unsupervised segmentation section (k-means & region growing)', () => {
      const ready = async (op: string) => {
        pick();
        httpMock.expectOne('/api/upload/').flush({ image_id: ID, url: '/media/src.png' });
        app.selectedOperation = op;
        app.onOperationChange();
      };

      it('shows the right controls for each operation', () => {
        const expected: Record<string, [boolean, boolean, boolean, boolean]> = {
          // op: [showKmeans, showRegion, showRegionSeeded, showRegionAuto]
          kmeans_seg: [true, false, false, false],
          region_grow_seeded: [false, true, true, false],
          region_grow_auto: [false, true, false, true],
          sobel: [false, false, false, false],
        };
        for (const [op, [km, rg, seeded, auto]] of Object.entries(expected)) {
          app.selectedOperation = op;
          app.onOperationChange();
          expect([app.showKmeans, app.showRegion, app.showRegionSeeded, app.showRegionAuto]).toEqual([km, rg, seeded, auto]);
          expect(app.showSeg).toBe(op !== 'sobel');
        }
      });

      it('sends the k-means settings', async () => {
        await ready('kmeans_seg');
        app.params.seg_k = 6;
        app.params.seg_space = 'rgb';
        app.params.seg_spatial = 0.4;
        const done = app.process();
        await tick();
        const req = httpMock.expectOne('/api/process/');
        const body = req.request.body as FormData;
        expect(body.get('filter_type')).toBe('kmeans_seg');
        expect(body.get('image_id')).toBe(ID);
        expect(body.get('seg_k')).toBe('6');
        expect(body.get('seg_space')).toBe('rgb');
        expect(body.get('seg_spatial')).toBe('0.4');
        expect(body.get('seg_max_size')).toBe('400');
        expect(body.get('rg_seeds')).toBeNull();
        req.flush({ processed_image: '/media/out.png', info: 'ok' });
        await done;
      });

      it('does not call the backend for seeded growing before any seed is placed', async () => {
        await ready('region_grow_seeded');
        await app.process();
        expect(app.error).toContain('seed');
        httpMock.expectNone('/api/process/');
      });

      it('sends seeds as row/col fractions of the image, plus the region-growing settings', async () => {
        await ready('region_grow_seeded');
        app.imgW = 101;
        app.imgH = 51;
        app.openDraw();
        app.onDrawDown({
          clientX: 50,
          clientY: 25,
          currentTarget: { getBoundingClientRect: () => ({ left: 0, top: 0, width: 101, height: 51 }) },
        } as unknown as PointerEvent);
        app.confirmDraw();
        expect(app.seeds).toEqual([[50, 25]]);
        expect(app.drawOpen).toBe(false);

        app.params.rg_thresh = 20;
        app.params.rg_criterion = 'seed';
        app.params.rg_connectivity = 4;
        const done = app.process();
        await tick();
        const req = httpMock.expectOne('/api/process/');
        const body = req.request.body as FormData;
        expect(body.get('filter_type')).toBe('region_grow_seeded');
        expect(JSON.parse(body.get('rg_seeds') as string)).toEqual([[0.5, 0.5]]);
        expect(body.get('rg_thresh')).toBe('20');
        expect(body.get('rg_criterion')).toBe('seed');
        expect(body.get('rg_connectivity')).toBe('4');
        req.flush({ processed_image: '/media/out.png', info: 'ok' });
        await done;
      });

      it('lets a single click be confirmed as a seed (a contour needs three)', async () => {
        await ready('region_grow_seeded');
        app.openDraw();
        app.draft = [[3, 4]];
        app.confirmDraw();
        expect(app.seeds.length).toBe(1);

        app.selectedOperation = 'contour_measure';
        app.onOperationChange();
        app.openDraw();
        app.draft = [[3, 4]];
        app.confirmDraw();
        expect(app.contour.length).toBe(0);
        expect(app.drawOpen).toBe(true);
      });

      it('automatic growing needs no seeds and sends the minimum region size', async () => {
        await ready('region_grow_auto');
        app.params.rg_min_pct = 0.5;
        const done = app.process();
        await tick();
        const req = httpMock.expectOne('/api/process/');
        const body = req.request.body as FormData;
        expect(body.get('rg_seeds')).toBeNull();
        expect(body.get('rg_min_pct')).toBe('0.5');
        req.flush({ processed_image: '/media/out.png', info: 'ok' });
        await done;
      });

      it('keeps the gray toggle and treats results as figures', async () => {
        await ready('kmeans_seg');
        expect(app.showGrayToggle).toBe(true);
        const done = app.process();
        await tick();
        httpMock.expectOne('/api/process/').flush({ processed_image: '/media/out.png' });
        await done;
        expect(app.runs[0].isChart).toBe(true);
        expect(app.canFurther(app.runs[0])).toBe(false);
      });
    });
  });
});