import React from 'react';

interface ErrorBoundaryState {
  hasError: boolean;
  message: string;
}

export class ErrorBoundary extends React.Component<
  { children: React.ReactNode },
  ErrorBoundaryState
> {
  public state: ErrorBoundaryState = {
    hasError: false,
    message: '',
  };

  public static getDerivedStateFromError(error: Error): ErrorBoundaryState {
    return {
      hasError: true,
      message: error?.message || 'An unexpected rendering error occurred.',
    };
  }

  public componentDidCatch(error: Error): void {
    console.warn('[SimuView] Recovered from UI error:', error);
  }

  private readonly handleReset = (): void => {
    this.setState({ hasError: false, message: '' });
  };

  public render(): React.ReactNode {
    if (!this.state.hasError) {
      return this.props.children;
    }

    return (
      <div
        style={{
          width: '100vw',
          height: '100vh',
          display: 'flex',
          alignItems: 'center',
          justifyContent: 'center',
          background: '#06090f',
          color: '#e2e8f0',
          fontFamily: "'Inter', -apple-system, BlinkMacSystemFont, sans-serif",
          padding: 24,
        }}
      >
        <div
          style={{
            maxWidth: 420,
            width: '100%',
            padding: '20px 22px',
            borderRadius: 10,
            background: 'rgba(11, 16, 26, 0.96)',
            border: '1px solid rgba(148, 163, 184, 0.28)',
            boxShadow: '0 16px 40px rgba(0, 0, 0, 0.55)',
          }}
        >
          <div
            style={{
              fontSize: 12,
              fontWeight: 700,
              letterSpacing: '0.08em',
              textTransform: 'uppercase',
              color: '#f87171',
              marginBottom: 8,
            }}
          >
            Viewport Recovery
          </div>
          <div style={{ fontSize: 13, color: '#cbd5e1', lineHeight: 1.5, marginBottom: 16 }}>
            {this.state.message}
          </div>
          <button
            type="button"
            onClick={this.handleReset}
            style={{
              padding: '7px 14px',
              borderRadius: 6,
              border: '1px solid rgba(56, 189, 248, 0.45)',
              background: 'rgba(56, 189, 248, 0.14)',
              color: '#e0f2fe',
              fontSize: 12,
              fontWeight: 600,
              cursor: 'pointer',
            }}
          >
            Reload Workspace
          </button>
        </div>
      </div>
    );
  }
}
