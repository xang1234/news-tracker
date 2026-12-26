import '@testing-library/jest-dom/vitest';
import { configure } from '@testing-library/react';

// A page's first render in a cold worker can pass RTL's 1 s default when every file runs at once.
configure({ asyncUtilTimeout: 5000 });
