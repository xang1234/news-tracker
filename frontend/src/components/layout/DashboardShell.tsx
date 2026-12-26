import { Outlet, useNavigation } from 'react-router-dom';
import { Sidebar } from './Sidebar';
import { AuthModal } from '@/components/layout/AuthModal';

export function DashboardShell() {
  // 'loading' while a client navigation waits on a route's lazy chunk; the old page stays up meanwhile.
  const loading = useNavigation().state === 'loading';
  return (
    <div className="flex h-screen overflow-hidden bg-background text-foreground">
      {loading && (
        <div
          role="progressbar"
          aria-label="Loading page"
          className="fixed inset-x-0 top-0 z-50 h-0.5 animate-pulse bg-primary"
        />
      )}
      <Sidebar />
      <main aria-busy={loading} className="flex flex-1 flex-col overflow-y-auto">
        <Outlet />
      </main>
      <AuthModal />
    </div>
  );
}
