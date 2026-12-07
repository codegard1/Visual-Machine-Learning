import type { User } from 'netlify-identity-widget';

export interface IdentityUserInfo {
  readonly id: string;
  readonly email: string;
  readonly displayName: string;
}

export interface IdentityClient {
  init(): Promise<IdentityUserInfo | null>;
  getCurrentUser(): IdentityUserInfo | null;
  getAccessToken(): Promise<string | null>;
  openLogin(): void;
  logout(): Promise<void>;
  onAuthChange(listener: (user: IdentityUserInfo | null) => void): () => void;
  dispose(): void;
}

function toUserInfo(user: User | null): IdentityUserInfo | null {
  if (!user) return null;
  const email = user.email ?? '';
  const metaName =
    typeof user.user_metadata?.full_name === 'string' && user.user_metadata.full_name.trim().length > 0
      ? user.user_metadata.full_name.trim()
      : email.split('@')[0] || user.id.slice(0, 8);
  return {
    id: user.id,
    email,
    displayName: metaName,
  };
}

/**
 * Lazy-loaded browser wrapper around `netlify-identity-widget`.
 * Only dynamically imports the widget when cloud auth is active (`authRequired: true`).
 */
export class NetlifyIdentityClient implements IdentityClient {
  private widget: typeof import('netlify-identity-widget') | null = null;
  private currentUser: User | null = null;
  private readonly listeners = new Set<(user: IdentityUserInfo | null) => void>();
  private initialized = false;
  private disposed = false;

  private readonly handleLogin = (user?: User): void => {
    this.currentUser = user ?? null;
    this.widget?.close();
    this.emit();
  };

  private readonly handleLogout = (): void => {
    this.currentUser = null;
    this.emit();
  };

  async init(): Promise<IdentityUserInfo | null> {
    if (this.disposed) return null;
    if (!this.initialized) {
      const mod = await import('netlify-identity-widget');
      const widget = (mod.default ?? mod) as typeof import('netlify-identity-widget');
      if (this.disposed) return null;
      this.widget = widget;
      widget.on('login', this.handleLogin);
      widget.on('logout', this.handleLogout);
      widget.init();
      this.currentUser = widget.currentUser();
      this.initialized = true;
    }
    return toUserInfo(this.currentUser);
  }

  getCurrentUser(): IdentityUserInfo | null {
    return toUserInfo(this.currentUser);
  }

  async getAccessToken(): Promise<string | null> {
    if (!this.currentUser) return null;
    try {
      // `gotrue-js` User instances expose `jwt()` at runtime to refresh expired tokens,
      // though `@types/netlify-identity-widget` omits it from `User`.
      const userWithJwt = this.currentUser as User & { jwt?: (forceRefresh?: boolean) => Promise<string> };
      if (typeof userWithJwt.jwt === 'function') {
        const token = await userWithJwt.jwt();
        if (typeof token === 'string' && token.length > 0) return token;
      }
      const fallback = this.currentUser.token?.access_token;
      return typeof fallback === 'string' && fallback.length > 0 ? fallback : null;
    } catch {
      return null;
    }
  }

  openLogin(): void {
    this.widget?.open('login');
  }

  async logout(): Promise<void> {
    if (!this.widget) return;
    await this.widget.logout();
  }

  onAuthChange(listener: (user: IdentityUserInfo | null) => void): () => void {
    this.listeners.add(listener);
    return () => {
      this.listeners.delete(listener);
    };
  }

  dispose(): void {
    this.disposed = true;
    if (this.widget) {
      this.widget.off('login', this.handleLogin);
      this.widget.off('logout', this.handleLogout);
    }
    this.listeners.clear();
  }

  private emit(): void {
    if (this.disposed) return;
    const info = toUserInfo(this.currentUser);
    for (const listener of this.listeners) {
      listener(info);
    }
  }
}
