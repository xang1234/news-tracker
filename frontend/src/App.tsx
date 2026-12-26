import type { ComponentType } from 'react';
import { createBrowserRouter, Navigate, RouterProvider } from 'react-router-dom';
import { DashboardShell } from '@/components/layout/DashboardShell';

function PageLoader() {
  return (
    <div className="flex h-full items-center justify-center">
      <div className="h-6 w-6 animate-spin rounded-full border-2 border-primary border-t-transparent" />
    </div>
  );
}

// Route-level `lazy` instead of React.lazy + <Suspense>: the router loads the chunk before
// it commits the route, so nothing suspends and React's 300 ms fallback throttle never
// holds a loaded page back. DashboardShell shows progress while a navigation waits.
const page = (load: () => Promise<{ default: ComponentType }>) => ({
  lazy: () => load().then((m) => ({ Component: m.default })),
  hydrateFallbackElement: <PageLoader />,
});

const router = createBrowserRouter([
  {
    element: <DashboardShell />,
    children: [
      {
        index: true,
        ...page(() => import('@/pages/Dashboard')),
      },
      {
        path: 'catalysts',
        ...page(() => import('@/pages/Catalysts')),
      },
      {
        path: 'evidence',
        ...page(() => import('@/pages/EvidencePage')),
      },
      {
        path: 'divergence',
        ...page(() => import('@/pages/DivergencePage')),
      },
      {
        path: 'search',
        ...page(() => import('@/pages/Search')),
      },
      {
        path: 'documents',
        ...page(() => import('@/pages/Documents')),
      },
      {
        path: 'documents/:documentId',
        ...page(() => import('@/pages/DocumentDetail')),
      },
      {
        path: 'playground',
        ...page(() => import('@/pages/PlaygroundPage')),
      },
      {
        path: 'playground/:tab',
        ...page(() => import('@/pages/PlaygroundPage')),
      },
      {
        path: 'themes',
        ...page(() => import('@/pages/Themes')),
      },
      {
        path: 'themes/:themeId',
        ...page(() => import('@/pages/ThemeDetail')),
      },
      {
        path: 'alerts',
        ...page(() => import('@/pages/Alerts')),
      },
      {
        path: 'graph',
        ...page(() => import('@/pages/Graph')),
      },
      {
        path: 'entities',
        ...page(() => import('@/pages/Entities')),
      },
      {
        path: 'entities/:type/:normalized',
        ...page(() => import('@/pages/EntityDetail')),
      },
      {
        path: 'securities',
        element: <Navigate to="/settings?tab=securities" replace />,
      },
      {
        path: 'settings',
        ...page(() => import('@/pages/Settings')),
      },
      {
        path: '*',
        element: (
          <div className="flex h-full flex-col items-center justify-center gap-2">
            <span className="text-4xl font-bold text-muted-foreground">404</span>
            <span className="text-sm text-muted-foreground">Page not found</span>
          </div>
        ),
      },
    ],
  },
]);

export default function App() {
  return <RouterProvider router={router} />;
}
