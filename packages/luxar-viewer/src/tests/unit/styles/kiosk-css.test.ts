/** The kiosk class must hide every always-on widget actually mounted by the viewer. */

import { readFileSync } from 'node:fs';
import { dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { describe, expect, it } from 'vitest';
import { KIOSK_CHROME_HIDDEN_CLASS } from '../../../core/app/kiosk/apply-kiosk';
import { ruleBody, stripComments } from './_helpers/css-text';

const SRC = resolve(dirname(fileURLToPath(import.meta.url)), '../../..');
const read = (path: string): string => readFileSync(resolve(SRC, path), 'utf8');
const widgets = [
  ['ui/control-rail.ts', 'luxar-control-rail'],
  ['ui/control-rail.ts', 'luxar-control-rail-hint'],
  ['ui/dimension-sliders.ts', 'luxar-dimension-sliders'],
] as const;

describe('kiosk chrome CSS', () => {
  it('hides the mounted rail, its sibling hint, and dimension bar', () => {
    const selectors = widgets.map(([source, className]) => {
      expect(read(source)).toMatch(
        new RegExp(`className\\s*=\\s*['"][^'"]*\\b${className}(?:\\s|['"])`)
      );
      return `.${KIOSK_CHROME_HIDDEN_CLASS} .${className}`;
    });
    const css = stripComments(read('styles/components/kiosk.css'));
    expect(ruleBody(css, selectors.join(', '))).toMatch(/display:\s*none\s*!important\s*;/);
  });

  it('loads kiosk rules through the viewer stylesheet', () => {
    expect(stripComments(read('styles/index.css'))).toMatch(
      /@import\s+['"]\.\/components\/kiosk\.css['"]\s*;/
    );
  });
});
